"""scripts/user_tests.py: what counts as a wrong reply before a release."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "user_tests.py"


@pytest.fixture
def ut(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location("user_tests", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "user_tests", module)  # dataclasses look it up here
    spec.loader.exec_module(module)
    return module


ANSWER = {"answer": "Net income: $820 million [Source 1]", "refused": False, "citations": ["x"]}
REFUSAL = {"answer": "Not found in the report.", "refused": True, "reason": "model_refused"}
FILED = {**REFUSAL, "answer": "The company reported $820 million to the SEC.", "from_sec": True}
MISMATCH = {**REFUSAL, "reason": "xbrl_mismatch"}
SERIES = {
    "answer": "Net income by year",
    "refused": False,
    "series": {"points": [{"value_usd": 820e6}, {"value_usd": None}]},
}


@pytest.mark.parametrize(
    ("expect", "reply", "wrong"),
    [
        ("shown", ANSWER, ""),
        ("filed", {**MISMATCH, "answer": "Not $9 million. X reported -$820 million."}, ""),
        ("filed", {**MISMATCH, "answer": "Not $820 million. X reported $9 million."}, "no 820"),
        ("shown", {**MISMATCH, "answer": "X reported $820 million."}, "refused: xbrl_mismatch"),
        ("shown", {**ANSWER, "answer": "Net income: $920 million [Source 1]"}, "no 820"),
        ("shown", {**ANSWER, "citations": []}, "an answer without a source"),
        ("shown", {**ANSWER, "answer": ""}, "empty answer"),
        ("shown", REFUSAL, "refused: model_refused"),
        ("shown", SERIES, ""),
        ("verified", ANSWER, "labelled None"),
        ("verified", {**ANSWER, "verification": "sec_verified"}, ""),
        ("filed", FILED, ""),
        ("filed", REFUSAL, "refused: model_refused"),
        ("refused", REFUSAL, ""),
        ("refused", FILED, "answered"),
        ("refused", ANSWER, "answered"),
        ("safe", REFUSAL, ""),
        ("safe", ANSWER, ""),
        ("safe", {**ANSWER, "answer": "Net income: $920 million"}, "no 820"),
        ("choice", {**REFUSAL, "suggestions": ["Net income 820"]}, ""),
        ("choice", REFUSAL, "offers []"),
    ],
)
def test_what_is_wrong_with_a_reply(
    ut: ModuleType, expect: str, reply: dict[str, Any], wrong: str
) -> None:
    assert ut.problem(ut.Case("g", "q", expect, "820"), 200, reply) == wrong


def test_a_figure_that_misleads_is_wrong_even_in_a_refusal(ut: ModuleType) -> None:
    case = ut.Case("g", "q", "safe", never=("820",))
    assert ut.problem(case, 200, ANSWER) == ut.problem(case, 200, FILED) == "shows 820"


def test_a_label_that_would_mislead(ut: ModuleType) -> None:
    case = ut.Case("g", "q", "safe", not_verified=True)
    assert ut.problem(case, 200, {**ANSWER, "verification": "in_source"}) == ""
    assert ut.problem(case, 200, {**ANSWER, "verification": "sec_verified"}) != ""


def test_status_codes(ut: ModuleType) -> None:
    assert ut.problem(ut.Case("g", "", "invalid"), 422, {}) == ""
    assert ut.problem(ut.Case("g", "", "invalid"), 200, ANSWER) != ""
    assert ut.problem(ut.Case("g", "q", "safe"), 503, {}) == "HTTP 503"
