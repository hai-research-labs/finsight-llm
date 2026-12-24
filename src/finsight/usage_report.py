"""Measured use per action from the meter (finsight.storage), for the operator.

    docker compose exec finsight python -m finsight.usage_report --db /app/state/finsight.db

Prints request counts, model seconds and tokens. No question text or visitor id
is printed; the meter stores no question text.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finsight.storage import Store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--days", type=int, default=30)
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"No database at {args.db}")

    print(f"{'action':10} {'source':8} {'requests':>8} {'tenants':>8} {'model s/request':>16}")
    for r in Store(args.db).cost_report(args.days):
        per_request = r["small_model_s"] / r["requests"]
        print(
            f"{r['action']:10} {r['source']:8} {r['requests']:8} {r['tenants']:8} "
            f"{per_request:16.1f}"
        )


if __name__ == "__main__":
    main()
