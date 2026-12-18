"""Build chat-format SFT files from the raw financial-qa-10K download.

    uv run python scripts/prepare_sft.py              # full dataset
    uv run python scripts/prepare_sft.py --limit 300  # small set for a pipeline smoke run

Writes data/processed/sft_train.jsonl, sft_val.jsonl and sft_stats.json.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from finsight.data import load_qa10k
from finsight.data.sft import (
    SFTConfig,
    SFTExample,
    build_sft_examples,
    is_grounded,
    split_by_company,
)
from finsight.paths import PROCESSED_DIR, QA10K_RAW


def write_jsonl(path: Path, examples: list[SFTExample]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.to_json(), ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="use only N source rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refusal-fraction", type=float, default=0.2)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    config = SFTConfig(
        refusal_fraction=args.refusal_fraction, val_fraction=args.val_fraction, seed=args.seed
    )

    rows, report = load_qa10k(QA10K_RAW)
    print(f"Loaded: {report.summary()}")

    grounded = [e for e in rows if is_grounded(e)]
    print(f"Grounded (answer numbers found in context): {len(grounded)}/{len(rows)}")

    if args.limit is not None:
        grounded = random.Random(args.seed).sample(grounded, min(args.limit, len(grounded)))

    train_rows, val_rows = split_by_company(grounded, config.val_fraction, config.seed)
    train = build_sft_examples(train_rows, config)
    val = build_sft_examples(val_rows, config)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    write_jsonl(PROCESSED_DIR / "sft_train.jsonl", train)
    write_jsonl(PROCESSED_DIR / "sft_val.jsonl", val)

    stats = {
        "config": vars(config) | {"limit": args.limit},
        "rows_loaded": len(rows),
        "rows_grounded": len(grounded),
        "train": dict(Counter(e.kind for e in train)),
        "val": dict(Counter(e.kind for e in val)),
        "train_tickers": len({e.ticker for e in train}),
        "val_tickers": sorted({e.ticker for e in val}),
    }
    (PROCESSED_DIR / "sft_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
