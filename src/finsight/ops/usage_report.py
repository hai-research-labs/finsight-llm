"""Measured use per action from the meter (finsight.ops.storage), for the operator.

    docker compose exec finsight python -m finsight.ops.usage_report --db /app/state/finsight.db

Prints request counts and, per request, model seconds and tokens. No question text or visitor id
is printed; the meter stores no question text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finsight.ops.storage import Store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"No database at {args.db}")

    print(
        f"{'action':11} {'source':8} {'requests':>8} {'tenants':>8} "
        f"{'model s':>8} {'tokens in':>10} {'tokens out':>10}"
    )
    for r in Store(args.db).cost_report(args.days):
        n = r["requests"]
        print(
            f"{r['action']:11} {r['source']:8} {n:8} {r['tenants']:8} "
            f"{r['small_model_s'] / n:8.1f} {r['small_prompt_tokens'] / n:10.0f} "
            f"{r['small_output_tokens'] / n:10.0f}"
        )


if __name__ == "__main__":
    main()
