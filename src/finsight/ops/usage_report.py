"""Measured use per channel and action from the meter (finsight.ops.storage), for the operator.

    docker compose exec finsight python -m finsight.ops.usage_report --db /app/state/finsight.db

Prints request counts, model seconds in total, and model seconds and tokens per request. No
question text or visitor id is printed; the meter stores no question text.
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
        f"{'channel':8} {'action':11} {'source':8} {'requests':>8} {'tenants':>8} "
        f"{'model s':>9} {'s each':>7} {'tokens in':>10} {'tokens out':>10}"
    )
    report = Store(args.db).cost_report(args.days)
    for r in report:
        n = r["requests"]
        print(
            f"{r['channel']:8} {r['action']:11} {r['source']:8} {n:8} {r['tenants']:8} "
            f"{r['small_model_s']:9.1f} {r['small_model_s'] / n:7.1f} "
            f"{r['small_prompt_tokens'] / n:10.0f} "
            f"{r['small_output_tokens'] / n:10.0f}"
        )
    total = sum(r["requests"] for r in report)
    seconds = sum(r["small_model_s"] for r in report)
    print(f"total: {total} requests, {seconds:.1f} model seconds")
    if interrupted := sum(r["interrupted"] for r in report):
        print(f"cost not known for {interrupted} request(s) that a restart cut off")


if __name__ == "__main__":
    main()
