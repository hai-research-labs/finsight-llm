"""Paired comparison of two eval runs on the same questions.

    uv run python scripts/compare_runs.py base-tpl-oracle ft-v31-oracle
    uv run python scripts/compare_runs.py heldout-base heldout-v31

Works on runs from scripts/evaluate.py (FinanceBench; only the plain-number
questions count) and scripts/eval_heldout.py. Prints correct / refused / wrong
for each run, how many questions only one of them gets right, and the exact
McNemar p-value: below 0.05, the difference in accuracy is unlikely to be luck.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from finsight.evaluation import mcnemar_p
from finsight.paths import DATA_DIR


def load(run: str) -> dict[str, dict[str, Any]]:
    path = DATA_DIR / "eval" / run / "predictions.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return {r["id"]: r for r in rows if r.get("answer_kind") == "number"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_a")
    parser.add_argument("run_b")
    args = parser.parse_args()

    a, b = load(args.run_a), load(args.run_b)
    ids = sorted(a.keys() & b.keys())
    for name, run in ((args.run_a, a), (args.run_b, b)):
        correct = sum(bool(run[i]["number_match"]) for i in ids)
        refused = sum(bool(run[i]["refused"]) for i in ids)
        wrong = len(ids) - correct - refused
        print(f"{name:28} correct {correct:4}  refused {refused:4}  wrong {wrong:4}")
    only_a = sum(bool(a[i]["number_match"]) and not b[i]["number_match"] for i in ids)
    only_b = sum(bool(b[i]["number_match"]) and not a[i]["number_match"] for i in ids)
    print(f"questions: {len(ids)}   only {args.run_a}: {only_a}   only {args.run_b}: {only_b}")
    print(f"McNemar p = {mcnemar_p(only_a, only_b):.3f}")


if __name__ == "__main__":
    main()
