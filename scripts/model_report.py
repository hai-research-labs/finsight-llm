"""Compare models on the same eval runs and write the study table.

    uv run python scripts/model_report.py llama32-3b qwen35-4b gemma4-e4b

The first model is the baseline. Reads ``data/eval/<model>-<suite>/`` runs
(see finsight.evals.comparison), prints a Markdown table and writes it plus the raw
numbers to ``data/eval/model-comparison.{md,json}`` for the website and the
engineering log, so no number is copied by hand.
"""

from __future__ import annotations

import argparse
import json

from finsight.evals.comparison import compare, to_markdown
from finsight.paths import DATA_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", help="run-name prefixes; the first is the baseline")
    parser.add_argument("--out", default="model-comparison")
    args = parser.parse_args()

    eval_dir = DATA_DIR / "eval"
    result = compare(eval_dir, args.models)
    md = to_markdown(result)
    (eval_dir / f"{args.out}.json").write_text(json.dumps(result, indent=2) + "\n")
    (eval_dir / f"{args.out}.md").write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
