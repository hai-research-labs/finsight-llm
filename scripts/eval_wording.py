"""Ask the running app the same facts in formal and loose wording (finsight.evals.wording).

    # terminal 1: the app on the GPU through Ollama, with the production prompt settings
    $env:FINSIGHT_BACKEND="ollama"; $env:FINSIGHT_OLLAMA_MODEL="finsight-e2b-sw-r16"
    $env:FINSIGHT_PROMPT_FORMAT="gemma4"; $env:FINSIGHT_ANSWER_FORMAT="show_work"
    $env:FINSIGHT_RATE_LIMIT_PER_MINUTE="1000"
    uv run uvicorn finsight.api:create_app --factory --port 8000
    # terminal 2
    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/eval_wording.py --run-name wording-before
    # after a change
    uv run python scripts/eval_wording.py --run-name wording-after
    uv run python scripts/compare_runs.py wording-before wording-after

The first run takes the reported values from the SEC and saves the facts to
data/eval/wording/facts.json. Later runs ask about the same facts, so two runs can be
compared; --rebuild makes a new set. "--wordings everyday2" asks in everyday phrases that
the search vocabulary was not written for.

Writes data/eval/<run>/predictions.jsonl and summary.json, and prints a table.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx

from finsight.evals.wording import (
    ALL_WORDINGS,
    WORDINGS,
    Fact,
    filings_to_test,
    outcome,
    pick_facts,
    question,
    summarize,
)
from finsight.paths import DATA_DIR
from finsight.sec.edgar import EdgarClient, EdgarError
from finsight.sec.facts import select_facts

FACTS_FILE = DATA_DIR / "eval" / "wording" / "facts.json"


def build_facts(library: list[dict[str, Any]], per_company: int, client: EdgarClient) -> list[Fact]:
    facts: list[Fact] = []
    for i, (ticker, year) in enumerate(filings_to_test(library)):
        try:
            ref = client.find_10k(ticker, year)
            reported = select_facts(client.company_facts(ref.cik), ref.accession)
        except EdgarError as e:
            print(f"skip {ticker}: {e}")
            continue
        facts += pick_facts(ticker, year, reported, per_company, start=i * per_company)
    return facts


def load_facts(path: Path) -> list[Fact]:
    return [Fact(**f) for f in json.loads(path.read_text("utf-8"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--per-company", type=int, default=3)
    parser.add_argument("--limit", type=int, default=None, help="first N facts only")
    parser.add_argument("--rebuild", action="store_true", help="make a new set of facts")
    parser.add_argument("--wordings", nargs="+", choices=ALL_WORDINGS, default=WORDINGS)
    args = parser.parse_args()

    out_dir = DATA_DIR / "eval" / args.run_name
    rows: list[dict[str, Any]] = []
    with httpx.Client(base_url=args.url, timeout=600) as app:
        health = app.get("/health").raise_for_status().json()
        if args.rebuild or not FACTS_FILE.exists():
            library = app.get("/library").raise_for_status().json()
            sec = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
            facts = build_facts(library, args.per_company, sec)
            FACTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            FACTS_FILE.write_text(json.dumps([asdict(f) for f in facts], indent=1), "utf-8")
        facts = load_facts(FACTS_FILE)[: args.limit]
        print(f"{len(facts)} facts x {len(args.wordings)} wordings, model {health['model']}")

        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for i, fact in enumerate(facts, start=1):
                for wording in args.wordings:
                    text = question(fact, wording)
                    resp = app.post("/ask", json={"question": text})
                    if resp.status_code != 200:
                        sys.exit(f"HTTP {resp.status_code} for {text!r}: {resp.text[:200]}")
                    data = resp.json()
                    result = outcome(data, fact)
                    row = {
                        "id": f"{fact.id}-{wording}",
                        "fact": fact.id,
                        "wording": wording,
                        "question": text,
                        "gold": fact.value,
                        "outcome": result,
                        "prediction": data["answer"],
                        "interpreted": data.get("interpreted"),
                        "reason": data["reason"],
                        "verification": data.get("verification"),
                        "latency_ms": data["latency_ms"],
                        # For scripts/compare_runs.py.
                        "answer_kind": "number",
                        "refused": data["refused"],
                        "number_match": result == "right",
                    }
                    rows.append(row)
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 10 == 0:
                    print(f"[{i}/{len(facts)}]", flush=True)

    summary = summarize(rows)
    report = {"run_name": args.run_name, "health": health, "wordings": summary}
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print("\nlost / gained: right only when asked formally / only in this wording")
    print(
        f"{'wording':10}{'right':>7}{'wrong':>7}{'declined':>10}{'verified':>10}{'lost':>6}{'gained':>8}{'p':>8}"
    )
    for name, s in summary.items():
        print(
            f"{name:10}{s['right']:7}{s['wrong']:7}{s['declined']:10}{s['verified']:10}{s['lost']:6}"
            f"{s['gained']:8}{s['mcnemar_p']:8.3f}"
        )


if __name__ == "__main__":
    main()
