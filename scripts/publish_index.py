"""Publish the built 10-K library index as a versioned Hugging Face dataset.

The index (chunks + embeddings, ~63 MB) is derived data, so it is not in git.
The Docker build downloads it from this dataset, pinned to a commit, which
makes every image reproducible from git alone.

    $env:HF_TOKEN = Read-Host "HF token" -MaskInput
    python scripts/publish_index.py --repo yogasuhas/finsight-10k-index

Prints the dataset commit to pin as INDEX_REVISION in the Dockerfile.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi

INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "library" / "index"

CARD = """---
license: other
pretty_name: finsight-llm 10-K retrieval index
tags: [finance, sec, 10-k, retrieval]
---

Chunks of SEC 10-K filings (public EDGAR documents) with BAAI/bge-small-en-v1.5
embeddings, built by `scripts/build_library.py` in
https://github.com/hai-research-labs/finsight-llm. Used by its Docker image.

Files: `chunks.jsonl` (text + filing metadata), `embeddings.npy`, `meta.json`.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="owner/name of the dataset")
    parser.add_argument("--index-dir", type=Path, default=INDEX_DIR)
    args = parser.parse_args()

    meta = args.index_dir / "meta.json"
    if not meta.exists():
        raise SystemExit(f"No index at {args.index_dir}: run scripts/build_library.py first")
    n_chunks = sum(1 for _ in (args.index_dir / "chunks.jsonl").open(encoding="utf-8"))

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True)
    api.upload_file(
        path_or_fileobj=CARD.encode(),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="dataset",
    )
    info = api.upload_folder(
        folder_path=str(args.index_dir),
        repo_id=args.repo,
        repo_type="dataset",
        allow_patterns=["chunks.jsonl", "embeddings.npy", "meta.json"],
        commit_message=f"Index: {n_chunks} chunks",
    )
    print(json.dumps({"repo": args.repo, "chunks": n_chunks, "revision": info.oid}))
    print(f"Pin it in the Dockerfile:  ARG INDEX_REVISION={info.oid}")


if __name__ == "__main__":
    main()
