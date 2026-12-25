"""Download and index the training companies' 10-Ks, and build plain question-answer examples.

    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/build_sft_corpus.py                  # download, index, build
    uv run python scripts/build_sft_corpus.py --skip-download  # rebuild examples from cache

Steps: (1) latest 10-K + XBRL company facts for each training company (none of
them in FinanceBench), (2) a separate search index in data/sft_v2/index (the
serving library is not touched), (3) for each question, the top-4 chunks from
our own retriever become the prompt, (4) mix in some v1 examples, split by
company, write data/processed/sft_v2_{train,val}.jsonl + sft_v2_stats.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

from finsight.data.companies import FINANCEBENCH_TICKERS, TRAIN_TICKERS, VAL_TICKERS
from finsight.data.corpus import download_corpus
from finsight.data.questions import answer_for, items_for, to_messages
from finsight.paths import DATA_DIR, PROCESSED_DIR
from finsight.prompts import REFUSAL
from finsight.rag.index import FastEmbedder, HybridIndex
from finsight.rag.retriever import LibraryRetriever, _short_name
from finsight.schemas import Filters
from finsight.sec.edgar import EdgarClient
from finsight.sec.facts import select_facts

WORK_DIR = DATA_DIR / "sft_v2"


def build_examples(seed: int) -> tuple[list[dict[str, Any]], Counter[str]]:
    filings: dict[str, Any] = json.loads((WORK_DIR / "filings.json").read_text("utf-8"))
    index = HybridIndex.load(WORK_DIR / "index", FastEmbedder())
    retriever = LibraryRetriever(index, k=4)
    stats: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for ticker, f in filings.items():
        facts = select_facts(
            json.loads((WORK_DIR / "facts" / f"{ticker}.json").read_text("utf-8")), f["accession"]
        )
        company = _short_name(f["company"]).rstrip(" &").title()  # "ELI LILLY & Co" -> "Eli Lilly"
        fy = int(f["fiscal_year"])
        for year in (fy, fy - 1):  # a 10-K reports the prior year too
            for item in items_for(company, facts, year):
                hits = retriever.search(item.question, Filters(ticker=ticker, year=fy))
                chunks = [h.chunk.text for h in hits]
                answer = answer_for(item, chunks)
                if answer is None:
                    stats["dropped_partial"] += 1
                    continue
                kind = "refusal" if answer == REFUSAL else "answer"
                stats[f"{kind}:{item.key}"] += 1
                rows.append(
                    {"messages": to_messages(item.question, chunks, answer), "ticker": ticker,
                     "kind": kind, "source": "v2"}
                )  # fmt: skip
    random.Random(seed).shuffle(rows)
    return rows, stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--max-words", type=int, default=300)
    parser.add_argument("--refusal-fraction", type=float, default=0.1)
    parser.add_argument("--v1-fraction", type=float, default=0.3, help="share of v1 rows in train")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not args.skip_download:
        client = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
        banned = set(FINANCEBENCH_TICKERS.values())
        tickers = [t for t in TRAIN_TICKERS if t not in banned]
        download_corpus(client, tickers, args.max_words, WORK_DIR)

    rows, stats = build_examples(args.seed)
    answers = [r for r in rows if r["kind"] == "answer"]
    refusals = [r for r in rows if r["kind"] == "refusal"]
    max_refusals = int(args.refusal_fraction * len(answers) / (1 - args.refusal_fraction))
    rows = answers + refusals[:max_refusals]

    train = [r for r in rows if r["ticker"] not in VAL_TICKERS]
    val = [r for r in rows if r["ticker"] in VAL_TICKERS]
    v1 = [json.loads(line) for line in (PROCESSED_DIR / "sft_train.jsonl").open(encoding="utf-8")]
    rng = random.Random(args.seed)
    n_v1 = int(args.v1_fraction * len(train) / (1 - args.v1_fraction))
    train += [{**r, "source": "v1"} for r in rng.sample(v1, min(n_v1, len(v1)))]
    rng.shuffle(train)

    for name, data in (("train", train), ("val", val)):
        path = PROCESSED_DIR / f"sft_v2_{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {
        "train": dict(Counter(f"{r['source']}:{r['kind']}" for r in train)),
        "val": dict(Counter(r["kind"] for r in val)),
        "train_companies": len({r["ticker"] for r in train if r["source"] == "v2"}),
        "val_companies": sorted({r["ticker"] for r in val}),
        "refusals_available": len(refusals),
        "by_question": dict(sorted(stats.items())),
        "prompt_chars_median": sorted(len(r["messages"][1]["content"]) for r in train)[
            len(train) // 2
        ],
    }
    out: Path = PROCESSED_DIR / "sft_v2_stats.json"
    out.write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
