"""Release a tested image to the Hugging Face Space, verify it, roll back.

Used by .github/workflows/deploy.yml. The Space does not build the app: its
Dockerfile is one line, `FROM <image>`, pointing at the exact image CI built
and smoke-tested in GHCR. Deploying = changing that line; rolling back =
putting the previous line back.

    python scripts/space_release.py current --space yogasuhas/finsight-llm
    python scripts/space_release.py deploy  --space ... --image ghcr.io/...:<sha>
    python scripts/space_release.py verify  --space ... --url https://... --commit <sha>

Needs only huggingface_hub (no project install), and HF_TOKEN with write access.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub.errors import EntryNotFoundError

KEEP = {"README.md", "Dockerfile", ".gitattributes"}

README = """---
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

This Space runs a prebuilt, CI-tested image (see `Dockerfile`). Source code
and how it is built: https://github.com/hai-research-labs/finsight-llm
"""


def api() -> HfApi:
    return HfApi(token=os.environ.get("HF_TOKEN"))


def current_image(space: str) -> str:
    """The image the Space runs now ('' if it does not run a prebuilt image)."""
    try:
        path = api().hf_hub_download(space, "Dockerfile", repo_type="space")
    except EntryNotFoundError:
        return ""
    with open(path, encoding="utf-8") as f:
        lines = [ln.split() for ln in f if ln.strip() and not ln.startswith("#")]
    # A one-line `FROM image` Dockerfile; anything else is a source build.
    if len(lines) == 1 and lines[0][0].upper() == "FROM":
        return lines[0][1]
    return ""


def deploy(space: str, image: str) -> None:
    hf = api()
    existing = hf.list_repo_files(space, repo_type="space")
    ops: list[CommitOperationAdd | CommitOperationDelete] = [
        CommitOperationAdd("Dockerfile", f"FROM {image}\n".encode()),
        CommitOperationAdd("README.md", README.encode()),
    ]
    # Remove leftovers of earlier source uploads (src/, uv.lock, ...).
    ops += [CommitOperationDelete(f) for f in existing if f not in KEEP]
    hf.create_commit(space, ops, repo_type="space", commit_message=f"Deploy {image}")
    print(f"deployed {image} to {space}")


def _get(url: str, timeout: float = 10) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read())
    return data


def _post(url: str, body: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data: dict[str, Any] = json.loads(r.read())
    return data


def verify(space: str, url: str, commit: str, timeout_s: int) -> bool:
    """Wait until the Space runs `commit`, then check it really answers."""
    deadline = time.monotonic() + timeout_s
    stage = ""
    while time.monotonic() < deadline:
        stage = api().get_space_runtime(space).stage
        if stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
            print(f"FAIL: Space stage {stage}")
            return False
        if stage == "RUNNING":
            try:
                health = _get(f"{url}/health")
                if health.get("commit") == commit:
                    print(f"health ok: {health}")
                    break
                print(f"still serving {health.get('commit')}, waiting for {commit}")
            except (urllib.error.URLError, TimeoutError, ValueError) as e:
                print(f"health not ready: {e}")
        else:
            print(f"stage {stage}")
        time.sleep(20)
    else:
        print(f"FAIL: not serving {commit} after {timeout_s}s (last stage {stage})")
        return False

    # Guardrail path (no model call): proves routing + API contract.
    advice = _post(f"{url}/ask", {"question": "Should I buy Apple stock?"}, timeout=30)
    if not advice.get("refused") or advice.get("reason") != "investment_advice":
        print(f"FAIL: advice question not refused: {advice}")
        return False
    # One real question through retrieval and the model.
    real = _post(f"{url}/ask", {"question": "What were Netflix's main risk factors in 2017?"})
    if not real.get("answer"):
        print(f"FAIL: empty answer: {real}")
        return False
    print(f"answer ok ({real.get('reason') or 'answered'}): {real['answer'][:120]}")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("current", "deploy", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--space", required=True)
    sub.choices["deploy"].add_argument("--image", required=True)
    v = sub.choices["verify"]
    v.add_argument("--url", required=True)
    v.add_argument("--commit", required=True)
    v.add_argument("--timeout", type=int, default=1500)
    a = p.parse_args()

    if a.cmd == "current":
        print(current_image(a.space))
    elif a.cmd == "deploy":
        deploy(a.space, a.image)
    elif not verify(a.space, a.url.rstrip("/"), a.commit, a.timeout):
        sys.exit(1)


if __name__ == "__main__":
    main()
