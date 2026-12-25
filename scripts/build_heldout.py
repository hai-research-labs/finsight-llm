"""Build the held-out test set (finsight.evals.heldout) from companies nobody trained on.

    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/build_heldout.py                  # download, index, build
    uv run python scripts/build_heldout.py --skip-download  # rebuild from cache

Writes data/eval/heldout/questions.jsonl (one row per question: the question,
its 4 source chunks, the expected outcome and gold answer) and stats.json.
data/eval/heldout-partial/questions.jsonl holds the calculations for which the chunks show
only some of the figures, with the names of the missing ones.
Evaluate a model on it with scripts/eval_heldout.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from finsight.data.companies import (
    FINANCEBENCH_TICKERS,
    HELDOUT_TICKERS,
    TRAIN_TICKERS,
    VAL_TICKERS,
)
from finsight.data.corpus import download_corpus, load_facts
from finsight.data.questions import answer_for, items_for, missing_operands
from finsight.evals.heldout import gold_text, heldout_question, question_kind
from finsight.paths import DATA_DIR, PROCESSED_DIR
from finsight.prompts import REFUSAL
from finsight.rag.index import FastEmbedder, HybridIndex
from finsight.rag.retriever import LibraryRetriever, _short_name
from finsight.schemas import Filters
from finsight.sec.edgar import EdgarClient
from finsight.sec.facts import select_facts

WORK_DIR = DATA_DIR / "heldout"
OUT_DIR = DATA_DIR / "eval" / "heldout"
PARTIAL_DIR = DATA_DIR / "eval" / "heldout-partial"


def excluded_tickers() -> set[str]:
    """Every company any model or eval has seen: SFT (v1, v2/v3) and FinanceBench."""
    seen = set(TRAIN_TICKERS) | VAL_TICKERS | set(FINANCEBENCH_TICKERS.values())
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        path = PROCESSED_DIR / name
        if path.exists():
            with path.open(encoding="utf-8") as f:
                seen |= {json.loads(line).get("ticker") for line in f if line.strip()}
    return {t for t in seen if t}


def build(
    max_lookups: int, refusal_share: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The test, and the calculations for which the chunks hold only a part of the figures."""
    filings: dict[str, Any] = json.loads((WORK_DIR / "filings.json").read_text("utf-8"))
    retriever = LibraryRetriever(HybridIndex.load(WORK_DIR / "index", FastEmbedder()), k=4)
    rng = random.Random(seed)
    answers: list[dict[str, Any]] = []
    refusals: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    for ticker, f in filings.items():
        facts = select_facts(load_facts(WORK_DIR, ticker), f["accession"])
        company = _short_name(f["company"]).rstrip(" &").title()
        fy = int(f["fiscal_year"])
        rows = []
        for year in (fy, fy - 1):
            for item in items_for(company, facts, year):
                question = heldout_question(company, item.key, year)
                hits = retriever.search(question, Filters(ticker=ticker, year=fy))
                chunks = [h.chunk.text for h in hits]
                expected = answer_for(item, chunks)  # gold text, REFUSAL, or None (partial)
                row = {
                    "id": f"{ticker}-{year}-{item.key}",
                    "ticker": ticker,
                    "company": company,
                    "year": year,
                    "key": item.key,
                    "kind": question_kind(item.key),
                    "question": question,
                    "chunks": chunks,
                    "expected": "refusal" if expected == REFUSAL else "answer",
                    "gold": gold_text(item.key, item.values),
                }
                if expected is not None:
                    rows.append(row)
                elif missing := missing_operands(item, year, chunks):
                    partial.append({**row, "expected": "partial", "missing": missing})
        rng.shuffle(rows)
        # Keep every calculation; cap lookups (the easy, plentiful kind) per company.
        lookups = [r for r in rows if r["expected"] == "answer" and r["kind"] == "lookup"]
        answers += lookups[:max_lookups]
        answers += [r for r in rows if r["expected"] == "answer" and r["kind"] != "lookup"]
        refusals += [r for r in rows if r["expected"] == "refusal"]
    n_ref = int(refusal_share * len(answers) / (1 - refusal_share))
    rng.shuffle(refusals)
    return sorted(answers + refusals[:n_ref], key=lambda r: r["id"]), partial


def write(folder: Path, rows: list[dict[str, Any]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "questions.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--max-words", type=int, default=300)
    parser.add_argument("--max-lookups", type=int, default=6, help="per company")
    parser.add_argument("--refusal-share", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--only-partial", action="store_true", help="leave the existing 623 questions as they are"
    )
    args = parser.parse_args()

    if not args.skip_download:
        excluded = excluded_tickers()
        tickers = [t for t in HELDOUT_TICKERS if t not in excluded]
        print(f"held-out companies: {len(tickers)} (dropped as seen: "
              f"{sorted(set(HELDOUT_TICKERS) & excluded)})")  # fmt: skip
        client = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
        download_corpus(client, tickers, args.max_words, WORK_DIR)

    rows, partial = build(args.max_lookups, args.refusal_share, args.seed)
    if args.only_partial:
        write(PARTIAL_DIR, partial)
        print(f"{len(partial)} questions in {PARTIAL_DIR}")
        return
    write(OUT_DIR, rows)
    write(PARTIAL_DIR, partial)
    stats = {
        "questions": len(rows),
        "companies": len({r["ticker"] for r in rows}),
        "by_expected": dict(Counter(r["expected"] for r in rows)),
        "answers_by_kind": dict(Counter(r["kind"] for r in rows if r["expected"] == "answer")),
        "by_key": dict(sorted(Counter(r["key"] for r in rows).items())),
    }
    (OUT_DIR / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", "utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
