"""Download the training and evaluation datasets into data/raw/.

    uv run python scripts/download_data.py

Writes:
    data/raw/financial_qa_10k.jsonl   training (virattt/financial-qa-10K)
    data/raw/financebench.jsonl       evaluation (PatronusAI/financebench open sample)
    data/raw/manifest.json            exact dataset commits + row counts

Reproducibility: the manifest records the commit SHA each file came from.
Pass --qa10k-revision / --financebench-revision with those SHAs to
re-download exactly the same data later.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from finsight.data import load_financebench, load_qa10k
from finsight.paths import FINANCEBENCH_RAW, MANIFEST, QA10K_RAW, RAW_DIR

QA10K_REPO = "virattt/financial-qa-10K"
FINANCEBENCH_REPO = "PatronusAI/financebench"
FINANCEBENCH_FILE = "financebench_merged.jsonl"


def resolve_sha(repo_id: str, revision: str | None) -> str:
    """Turn a branch name (or None = main) into an immutable commit SHA."""
    info = HfApi().dataset_info(repo_id, revision=revision)
    if info.sha is None:
        raise RuntimeError(f"Could not resolve a commit for {repo_id}@{revision}")
    return info.sha


def download_qa10k(revision: str, out: Path) -> None:
    # Imported here: `datasets` is heavy and only this function needs it.
    from datasets import load_dataset

    ds = load_dataset(QA10K_REPO, split="train", revision=revision)
    ds.to_json(str(out), lines=True, force_ascii=False)


def download_financebench(revision: str, out: Path) -> None:
    cached = hf_hub_download(
        repo_id=FINANCEBENCH_REPO,
        filename=FINANCEBENCH_FILE,
        repo_type="dataset",
        revision=revision,
    )
    shutil.copyfile(cached, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qa10k-revision", default=None, help="commit SHA (default: latest)")
    parser.add_argument(
        "--financebench-revision", default=None, help="commit SHA (default: latest)"
    )
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    qa_sha = resolve_sha(QA10K_REPO, args.qa10k_revision)
    print(f"Downloading {QA10K_REPO}@{qa_sha[:10]} ...")
    download_qa10k(qa_sha, QA10K_RAW)
    qa_examples, qa_report = load_qa10k(QA10K_RAW)
    print(f"  financial-qa-10K: {qa_report.summary()}")

    fb_sha = resolve_sha(FINANCEBENCH_REPO, args.financebench_revision)
    print(f"Downloading {FINANCEBENCH_REPO}@{fb_sha[:10]} ...")
    download_financebench(fb_sha, FINANCEBENCH_RAW)
    fb_examples, fb_report = load_financebench(FINANCEBENCH_RAW)
    print(f"  FinanceBench: {fb_report.summary()}")

    manifest = {
        "downloaded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "datasets": {
            "financial_qa_10k": {
                "repo": QA10K_REPO,
                "revision": qa_sha,
                "file": QA10K_RAW.name,
                "rows_raw": qa_report.total,
                "rows_clean": len(qa_examples),
                "role": "training",
            },
            "financebench": {
                "repo": FINANCEBENCH_REPO,
                "revision": fb_sha,
                "file": FINANCEBENCH_RAW.name,
                "rows_raw": fb_report.total,
                "rows_clean": len(fb_examples),
                "role": "evaluation only, never used for training",
                "license": "cc-by-nc-4.0",
            },
        },
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {MANIFEST}")


if __name__ == "__main__":
    main()
