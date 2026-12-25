"""Collect the experiments, with the answer to every question, into one folder to publish.

    uv run python scripts/build_experiments.py

Reads docs/experiments.toml, the runs under data/eval and the training logs under
models/runs. Writes data/experiments: README.md, experiments.json, the answers of each run,
the training logs and manifest.json with a checksum for every file. Nothing is uploaded.
See finsight.evals.experiments for what is left out.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from finsight.evals.experiments import build
from finsight.paths import DATA_DIR, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT

CARD = """---
license: mit
pretty_name: finWren experiments
language: [en]
tags: [finance, sec, 10-k, evaluation, fine-tuning]
configs:
  - config_name: heldout_fine_tuned
    data_files: runs/e2b-sft-q4-sw-heldout/predictions.jsonl
  - config_name: heldout_before
    data_files: runs/gemma4-e2b-sw-heldout/predictions.jsonl
  - config_name: loss_curve
    data_files: training/e2b-sw-r16/loss.csv
---

# finWren experiments

The tests behind [finWren](https://finwren.yogasuhas.com), a service that answers questions
about SEC 10-K reports with a small fine-tuned model: what was tried, what failed, what was
kept, and the answer to every question. The code is at
<https://github.com/hai-research-labs/finwren>.

## Files

- `experiments.json`: for each experiment the question, the result, the decision and the
  counts. The counts are computed from the answers in `runs/`.
- `runs/<run>/`: one row for each question, and `summary.json` with the settings.
- `training/<run>/`: settings, log and `loss.csv` of each fine-tune.
- `manifest.json`: size and SHA-256 of every file here, and of the training and test files
  that are not here.

## Tests

- **heldout:** 623 questions on 40 companies that are not in the training data. The right
  answers come from the companies' SEC filings (XBRL). For 93 of the questions the passages
  do not hold the answer, and the model should decline.
- **financebench:** 112 questions on 10-K reports from
  [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench). `oracle` runs get
  the right pages, `rag` runs use our search. FinanceBench has its own licence, so only its
  question ids are given here, with our answers and scores.
- **pages:** is the page with the answer among the first four passages?
- **search:** do the first four passages show every number that the answer needs?
- **wording:** 87 facts, each asked in six ways.

The first FinanceBench runs (`base-llama32-3b`, `rag-base-v1`, `ft-v1` to `ft-v3`) are scored in
an older way: every question with a number in its reference counts, also yes/no questions.
Compare them only with each other.

## What was not recorded

- GPU memory, console output and the version of the code at the time of each run.
- The checksums of the models that Ollama downloaded. `summary.json` gives their names.
- Checksums during training. Those in `manifest.json` were taken afterwards. Two logs show
  fewer rows than the files. For `e2b-sw-r16`, training left out examples longer than 3,328
  tokens (1,365 of 1,375 were used), and validation used a sample of 80, of which 73 fitted.
  For `qlora-r16-v1`, validation used a sample of 200 of 763.

## Use

The held-out questions are public from now on. A model trained after December 2026 may have
seen them.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DATA_DIR / "experiments")
    args = parser.parse_args()

    training = ["sft", "sft_v2", "sft_v3", "sft_v31", "sft_sw"]
    # The Llama runs v2 were trained on the file that was later kept as "for-v3".
    suffix = {"sft_v2": ".for-v3"}
    inputs = {
        f"training data/{name}_{part}": PROCESSED_DIR / f"{name}_{part}{suffix.get(name, '')}.jsonl"
        for name in training
        for part in ("train", "val")
    }
    inputs["held-out questions with their passages"] = (
        DATA_DIR / "eval" / "heldout" / "questions.jsonl"
    )
    manifest = build(
        PROJECT_ROOT / "docs" / "experiments.toml",
        DATA_DIR / "eval",
        MODELS_DIR / "runs",
        inputs,
        args.out,
        CARD,
    )
    size = sum(f["bytes"] for f in manifest["files"].values()) / 1e6
    print(f"{len(manifest['files'])} files, {size:.0f} MB in {args.out}")


if __name__ == "__main__":
    main()
