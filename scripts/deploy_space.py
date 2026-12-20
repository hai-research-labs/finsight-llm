"""Publish the app to a Hugging Face Docker Space by uploading its source.

Manual fallback only. Normal releases go through CD
(.github/workflows/deploy.yml + scripts/space_release.py), which deploys the
exact image CI built and tested instead of rebuilding on Hugging Face.

    $env:HF_TOKEN="hf_..."   # a write token
    uv run python scripts/deploy_space.py --space hai-research-labs/finsight-llm

Uploads the Dockerfile, the source and the lock file (the Docker build fetches
the 10-K index from its Hugging Face dataset). Hugging Face then builds the image and serves it at
https://huggingface.co/spaces/<space>. The Space README carries the metadata
HF needs (Docker SDK, port 7860).
"""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from finsight.paths import PROJECT_ROOT

SPACE_README = """---
title: finsight-llm
emoji: 📊
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Grounded Q&A over SEC 10-K filings
---

Ask questions about SEC 10-K filings. Answers cite their sources, or say the
data is insufficient. Not investment advice.

Source code: https://github.com/hai-research-labs/finsight-llm
"""

UPLOAD = [
    "Dockerfile",
    ".dockerignore",
    "pyproject.toml",
    "uv.lock",
    "LICENSE",
    "src/**",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="owner/name of the Space")
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(
        args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True
    )

    with tempfile.TemporaryDirectory() as tmp:
        readme = Path(tmp) / "README.md"
        readme.write_text(SPACE_README, encoding="utf-8")
        api.upload_file(
            path_or_fileobj=str(readme),
            path_in_repo="README.md",
            repo_id=args.space,
            repo_type="space",
        )
    api.upload_folder(
        folder_path=str(PROJECT_ROOT),
        repo_id=args.space,
        repo_type="space",
        allow_patterns=UPLOAD,
        ignore_patterns=["**/__pycache__/**"],
        commit_message="Deploy finsight-llm",
    )
    print(f"Deployed. Build logs: https://huggingface.co/spaces/{args.space}?logs=build")


if __name__ == "__main__":
    main()
