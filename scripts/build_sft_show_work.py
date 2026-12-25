"""Build the show-your-work SFT data (finsight.data.show_work) for the Gemma 4 E2B fine-tune.

    uv run python scripts/build_sft_show_work.py    # uses the corpus in data/sft_v2

Reuses the training corpus (latest 10-K + XBRL facts of the training
companies, already downloaded and indexed by scripts/build_sft_corpus.py), so no
new download. For every question the prompt is our retriever's top-4 chunks,
exactly as served, and the answer is the show-your-work block checked by the
calculator. Validation = VAL_TICKERS (whole companies held back); the held-out
test companies and FinanceBench companies are never used.

Writes data/processed/sft_sw_{train,val}.jsonl and sft_sw_stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from typing import Any

from finsight.data.companies import FINANCEBENCH_TICKERS, HELDOUT_TICKERS, VAL_TICKERS
from finsight.data.questions import items_for
from finsight.data.show_work import show_work_answer, to_messages
from finsight.evals.heldout import question_kind
from finsight.paths import DATA_DIR, PROCESSED_DIR
from finsight.rag.index import FastEmbedder, HybridIndex
from finsight.rag.retriever import LibraryRetriever, _short_name
from finsight.schemas import Filters
from finsight.sec.facts import select_facts

WORK_DIR = DATA_DIR / "sft_v2"


def build_rows() -> tuple[list[dict[str, Any]], Counter[str]]:
    filings: dict[str, Any] = json.loads((WORK_DIR / "filings.json").read_text("utf-8"))
    banned = set(HELDOUT_TICKERS) | set(FINANCEBENCH_TICKERS.values())
    retriever = LibraryRetriever(HybridIndex.load(WORK_DIR / "index", FastEmbedder()), k=4)
    stats: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for ticker, f in filings.items():
        if ticker in banned:
            raise SystemExit(f"{ticker} is a held-out or FinanceBench company")
        facts = select_facts(
            json.loads((WORK_DIR / "facts" / f"{ticker}.json").read_text("utf-8")), f["accession"]
        )
        company = _short_name(f["company"]).rstrip(" &").title()
        fy = int(f["fiscal_year"])
        for year in (fy, fy - 1):  # a 10-K reports the prior year too
            for item in items_for(company, facts, year):
                hits = retriever.search(item.question, Filters(ticker=ticker, year=fy))
                chunks = [h.chunk.text for h in hits]
                built = show_work_answer(item, year, chunks)
                kind = question_kind(item.key)
                stats[f"{built.why}:{kind}"] += 1
                if built.answer is None:
                    continue
                rows.append(
                    {
                        "messages": to_messages(item.question, chunks, built.answer),
                        "ticker": ticker,
                        "key": item.key,
                        "kind": kind,
                        "expected": built.why,  # "answer" | "refusal"
                    }
                )
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--refusal-share",
        type=float,
        default=0.25,
        help="refusals as a share of train rows (the baseline invented answers on 6 of 7)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows, stats = build_rows()
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    answers = [r for r in rows if r["expected"] == "answer"]
    refusals = [r for r in rows if r["expected"] == "refusal"]
    n_refusals = int(args.refusal_share * len(answers) / (1 - args.refusal_share))
    kept = answers + refusals[:n_refusals]
    rng.shuffle(kept)

    split = {
        "train": [r for r in kept if r["ticker"] not in VAL_TICKERS],
        "val": [r for r in kept if r["ticker"] in VAL_TICKERS],
    }
    for name, data in split.items():
        with (PROCESSED_DIR / f"sft_sw_{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        name: dict(sorted(Counter(f"{r['expected']}:{r['kind']}" for r in data).items()))
        for name, data in split.items()
    } | {
        "companies": {name: len({r["ticker"] for r in data}) for name, data in split.items()},
        "refusals_available": len(refusals),
        "built": dict(sorted(stats.items())),
        "answer_chars_max": max(len(r["messages"][-1]["content"]) for r in kept),
        "prompt_chars_median": sorted(len(r["messages"][1]["content"]) for r in kept)[
            len(kept) // 2
        ],
    }
    (PROCESSED_DIR / "sft_sw_stats.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
