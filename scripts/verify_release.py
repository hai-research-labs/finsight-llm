"""Check that a deployed URL serves a given commit and really answers.

Used by .github/workflows/deploy.yml after a release to the EC2 server.
Standard library only, so the runner needs no project install.

    python scripts/verify_release.py --url https://finwren.yogasuhas.com --commit <sha>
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
    # The second header keeps these questions apart from the visitors' in the meter.
    headers = {"Content-Type": "application/json", "X-Release-Check": "1"}
    req = urllib.request.Request(url, json.dumps(body).encode(), headers, method="POST")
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
        # OSError covers URLError, timeouts and a reset connection while the app starts.
        except (OSError, ValueError) as e:
            print(f"health not ready: {e}")
        time.sleep(poll_s)
    print(f"FAIL: not serving {commit} after {timeout_s}s")
    return False


# A question with one known answer in the pinned 10-K index (Apple 10-K, fiscal
# 2026, "Total net sales"). The release must answer it, cite a source and give
# this figure: a refusal or a wrong number fails the release (issue #21).
REAL_QUESTION = "What was Apple's total net sales in fiscal 2026?"
EXPECTED_FIGURE = "478,834"


def _post_retrying(
    url: str, body: dict[str, Any], attempts: int = 4, wait_s: float = 30
) -> dict[str, Any]:
    """POST, retrying while a proxy or the app reports a temporary error (502/503/504):
    the first answer after a restart can outlast a proxy timeout."""
    for attempt in range(1, attempts + 1):
        try:
            return _post(url, body)
        except urllib.error.HTTPError as e:
            if e.code not in (502, 503, 504) or attempt == attempts:
                raise
            print(f"HTTP {e.code} on attempt {attempt}, retrying in {wait_s:.0f}s")
            time.sleep(wait_s)
    raise AssertionError("unreachable")


def check_answers(url: str, wait_s: float = 30) -> bool:
    """One guardrail path (no model call) and one real question through the model."""
    advice = _post(f"{url}/ask", {"question": "Should I buy Apple stock?"}, timeout=30)
    if not advice.get("refused") or advice.get("reason") != "investment_advice":
        print(f"FAIL: advice question not refused: {advice}")
        return False
    real = _post_retrying(f"{url}/ask", {"question": REAL_QUESTION}, wait_s=wait_s)
    answer = str(real.get("answer") or "")
    if real.get("refused") or not answer:
        print(f"FAIL: real question refused or empty ({real.get('reason')}): {real}")
        return False
    if not real.get("citations"):
        print(f"FAIL: answer has no citation: {real}")
        return False
    if EXPECTED_FIGURE not in answer:
        print(f"FAIL: expected {EXPECTED_FIGURE} in the answer: {answer}")
        return False
    print(f"answer ok in {real.get('latency_ms')} ms: {answer[:120]}")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--url", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--timeout", type=int, default=600)
    a = p.parse_args()
    # Line-buffered output, so CI timestamps show how long each step took.
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    url = a.url.rstrip("/")
    if not (wait_for_commit(url, a.commit, a.timeout) and check_answers(url)):
        sys.exit(1)


if __name__ == "__main__":
    main()
