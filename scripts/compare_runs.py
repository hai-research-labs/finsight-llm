"""Paired comparison of two eval runs on the same questions.

    uv run python scripts/compare_runs.py base-tpl-oracle ft-v31-oracle
    uv run python scripts/compare_runs.py heldout-base heldout-v31

Works on runs from scripts/evaluate.py (FinanceBench; only the plain-number
questions count) and scripts/eval_heldout.py. Prints correct / refused / wrong
for each run, how many questions only one of them gets right, and the exact
McNemar p-value: below 0.05, the difference in accuracy is unlikely to be luck.
Both are given for the score as asked and for the score by value, which accepts
"$141,871 thousand" for "$142 million". Also prints, per run, the answers a visitor
would see (those that pass every check) and how many of them are right.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from finsight.evals.comparison import right_by_value
from finsight.evals.scoring import mcnemar_p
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
    # Evaluation keeps answers that a check failed (to score them); a visitor sees
    # only those that pass every check (no reason). Runs without reasons skip this.
    if all("reason" in run[i] for run in (a, b) for i in ids):
        for name, run in ((args.run_a, a), (args.run_b, b)):
            shown = [i for i in ids if run[i]["reason"] is None]
            good = sum(bool(run[i]["number_match"]) for i in shown)
            print(
                f"{name:28} shown {len(shown):4}  shown correct {good:4}  shown wrong "
                f"{len(shown) - good:4}"
            )
    for title, right in (
        ("as asked", lambda r: bool(r["number_match"])),
        ("by value, whatever the unit", right_by_value),
    ):
        good_a, good_b = ({i for i in ids if right(run[i])} for run in (a, b))
        only_a, only_b = len(good_a - good_b), len(good_b - good_a)
        print(f"\nScored {title}: {len(good_a)} and {len(good_b)} of {len(ids)} correct")
        print(f"only {args.run_a}: {only_a}   only {args.run_b}: {only_b}")
        print(f"McNemar p = {mcnemar_p(only_a, only_b):.3f}")


if __name__ == "__main__":
    main()
