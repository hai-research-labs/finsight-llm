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


def _fake_post(advice: dict[str, Any], real: dict[str, Any]) -> Any:
    def post(url: str, body: dict[str, Any], timeout: float = 300) -> dict[str, Any]:
        return advice if "buy" in body["question"] else real

    return post


def test_answers_pass(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        vr,
        "_post",
        _fake_post({"refused": True, "reason": "investment_advice"}, {"answer": "Risks: ..."}),
    )
    assert vr.check_answers("https://x")


def test_advice_not_refused_fails(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        vr, "_post", _fake_post({"refused": False, "answer": "Buy!"}, {"answer": "Risks"})
    )
    assert not vr.check_answers("https://x")


def test_empty_answer_fails(vr: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        vr, "_post", _fake_post({"refused": True, "reason": "investment_advice"}, {"answer": ""})
    )
    assert not vr.check_answers("https://x")
