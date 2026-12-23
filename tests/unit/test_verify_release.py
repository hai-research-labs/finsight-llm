"""scripts/verify_release.py: the post-deploy check that decides on a rollback."""

from __future__ import annotations

import importlib.util
import urllib.error
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "verify_release.py"


@pytest.fixture
def vr() -> ModuleType:
    spec = importlib.util.spec_from_file_location("verify_release", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_waits_until_new_commit_is_served(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    replies: list[Any] = [
        urllib.error.URLError("502 while the app restarts"),
        ConnectionResetError(104, "reset while the app process starts"),
        {"commit": "old"},
        {"commit": "new"},
    ]

    def fake_get(url: str, timeout: float = 10) -> dict[str, Any]:
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return dict(r)

    monkeypatch.setattr(vr, "_get", fake_get)
    assert vr.wait_for_commit("https://x", "new", timeout_s=60, poll_s=0)
    assert replies == []


def test_gives_up_when_commit_never_appears(
    vr: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vr, "_get", lambda url, timeout=10: {"commit": "old"})
    assert not vr.wait_for_commit("https://x", "new", timeout_s=0, poll_s=0)


GOOD = {
    "answer": "Total net sales, fiscal year 2026: $478,834 million [Source 1]",
    "refused": False,
    "citations": [{"tag": "Source 1"}],
    "latency_ms": 21000,
}
ADVICE = {"refused": True, "reason": "investment_advice"}


def _fake_post(advice: dict[str, Any], real: dict[str, Any] | Exception | list[Any]) -> Any:
    replies = real if isinstance(real, list) else [real]

    def post(url: str, body: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
        if "buy" in body["question"]:
            return advice
        r = replies.pop(0) if len(replies) > 1 else replies[0]
        if isinstance(r, Exception):
            raise r
        return dict(r)

    return post


def _http(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x/ask", code, "error", {}, None)  # type: ignore[arg-type]


def test_answers_pass(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vr, "_post", _fake_post(ADVICE, GOOD))
    assert vr.check_answers("https://x")


def test_advice_not_refused_fails(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vr, "_post", _fake_post({"refused": False, "answer": "Buy!"}, GOOD))
    assert not vr.check_answers("https://x")


@pytest.mark.parametrize(
    "real",
    [
        {**GOOD, "answer": ""},
        # Issue #21: a refusal used to pass because it is a non-empty answer.
        {**GOOD, "refused": True, "answer": "Insufficient verified data.", "citations": []},
        {**GOOD, "citations": []},
        {**GOOD, "answer": "Total net sales were $999 million [Source 1]"},
    ],
    ids=["empty", "refused", "no-citation", "wrong-figure"],
)
def test_bad_real_answer_fails(
    vr: ModuleType, monkeypatch: pytest.MonkeyPatch, real: dict[str, Any]
) -> None:
    monkeypatch.setattr(vr, "_post", _fake_post(ADVICE, real))
    assert not vr.check_answers("https://x")


def test_cold_start_gateway_timeout_is_retried(
    vr: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(vr, "_post", _fake_post(ADVICE, [_http(504), _http(503), GOOD]))
    assert vr.check_answers("https://x", wait_s=0)


def test_other_http_errors_are_not_retried(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vr, "_post", _fake_post(ADVICE, [_http(500), GOOD]))
    with pytest.raises(urllib.error.HTTPError):
        vr.check_answers("https://x", wait_s=0)
