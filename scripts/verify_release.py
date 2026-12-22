"""Check that a deployed URL serves a given commit and really answers.

Used by .github/workflows/deploy.yml after a release to the EC2 server.
Standard library only, so the runner needs no project install.

    python scripts/verify_release.py --url https://finsight.yogasuhas.com --commit <sha>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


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


def wait_for_commit(url: str, commit: str, timeout_s: int, poll_s: float = 10) -> bool:
    """Poll /health until it reports `commit` (the app restarts during a release)."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            health = _get(f"{url}/health")
            if health.get("commit") == commit:
                print(f"health ok: {health}")
                return True
            print(f"still serving {health.get('commit')}, waiting for {commit}")
        except (urllib.error.URLError, TimeoutError, ValueError) as e:
            print(f"health not ready: {e}")
        time.sleep(poll_s)
    print(f"FAIL: not serving {commit} after {timeout_s}s")
    return False


def check_answers(url: str) -> bool:
    """One guardrail path (no model call) and one real question through the model."""
    advice = _post(f"{url}/ask", {"question": "Should I buy Apple stock?"}, timeout=30)
    if not advice.get("refused") or advice.get("reason") != "investment_advice":
        print(f"FAIL: advice question not refused: {advice}")
        return False
    real = _post(f"{url}/ask", {"question": "What were Netflix's main risk factors in 2017?"})
    if not real.get("answer"):
        print(f"FAIL: empty answer: {real}")
        return False
    print(f"answer ok ({real.get('reason') or 'answered'}): {real['answer'][:120]}")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--timeout", type=int, default=600)
    a = p.parse_args()
    url = a.url.rstrip("/")
    if not (wait_for_commit(url, a.commit, a.timeout) and check_answers(url)):
        sys.exit(1)


if __name__ == "__main__":
    main()
