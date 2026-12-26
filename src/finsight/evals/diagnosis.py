"""What became of each question of evals/breakdown.py, and why it failed.

`outcome` says what a visitor saw: the right figure, a wrong one, an answer that a check
withheld, or no answer. `cause` names the first stage that went wrong:

- `reading`: the app took the question for something else, for example for the figure of the
  whole company, before it searched the report.
- `search`: the passages given to the model do not hold the figure.
- `model`: they hold it, and the model wrote another figure or declined.
- `calculator`: the model's own result was right and the computed one is not.
- `check`: the model's answer was right and a check withheld it.

A sixth cause, `scoring`, is a right answer that is counted as wrong. No rule can find it, so
the failures are read one by one (scripts/eval_breakdown.py writes them to failures.md).
Only failures of the model are a reason to train it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from finsight.checks.units import SCALES, says_negative
from finsight.evals.breakdown import Question
from finsight.evals.scoring import amounts

Outcome = Literal["right", "wrong", "one of two", "withheld", "declined"]
Cause = Literal["reading", "search", "model", "calculator", "check"]

# The question was not searched, or no company was found in it.
_BEFORE_SEARCH = {
    "ambiguous", "wrong_year", "no_item", "not_filed", "no_sources", "off_topic",
    "several_companies", "prompt_injection", "investment_advice", "share_price",
}  # fmt: skip
_POWERS = (1.0, *SCALES.values())
_CLOSE = 0.01
# An answer with more figures than this lists the table and does not say which one is meant.
_MOST_FIGURES = 4


@dataclass(frozen=True)
class Result:
    """One question as the app answered it."""

    shown: str  # the text the visitor saw
    reason: str | None  # why no answer was shown
    written: str = ""  # what the model wrote; "" when it was not asked
    passages: Sequence[str] = ()  # what the model was given
    from_sec: bool = False  # the figure shown is the company's SEC data
    model_result: str | None = None  # the model's own result of a calculation


def _near(value: float, wanted: float, decimals: int) -> bool:
    return abs(value - wanted) <= _CLOSE * abs(wanted) or round(wanted, decimals) == value


def states(text: str, value: float, unit: str, *, any_unit: bool = False) -> bool:
    """The text gives this figure. Dollars must have the right unit and sign, unless
    `any_unit`. For a figure "as printed", the table's own unit is not known."""
    for number, decimals, shown in amounts(text):
        if unit == "percent" or shown == "%":
            if unit != "USD" and shown not in SCALES and _near(abs(number), abs(value), decimals):
                return True
            continue
        if unit == "USD" and not any_unit:
            scale = SCALES.get(shown, 1.0)
            negative = number < 0 or "(" in text or says_negative(text, growth=False)
            if _near(abs(number), abs(value) / scale, decimals) and (value >= 0 or negative):
                return True
        elif any(
            _near(abs(number), abs(value) * factor, decimals)
            for power in _POWERS
            for factor in (power, 1 / power)
        ):
            return True
    return False


def holds(passage: str, question: Question, value: float) -> bool:
    """The passage prints the figure and at least half of the words of its row or part: a
    table may shorten them ("Rail" for the segment Rail Operations)."""
    words = set(re.findall(r"[a-z]{3,}", _american(question.part or question.item).lower()))
    text = _american(passage).lower()
    if 2 * sum(word in text for word in words) < len(words):
        return False
    powers = _POWERS if question.unit == "USD" else (1.0,)
    return any(
        abs(abs(number) - abs(value) / power) <= 0.5 * 10**-decimals * 1.001
        and (_digits(number, decimals) >= (2 if unit else 3) or abs(number) == abs(value) / power)
        and (power == 1.0 or _digits(number, decimals) > 1)
        and number != 0
        for number, decimals, unit in amounts(passage)
        for power in powers
    )


def _digits(number: float, decimals: int) -> int:
    """How many digits a figure has: a lone "3" is no sign of $2,834 million."""
    return len(f"{abs(number):.{decimals}f}".replace(".", "").lstrip("0"))


def names_printed(questions: Iterable[Question], reports: Mapping[str, str]) -> list[Question]:
    """Without the questions whose segment, product or region the report calls something else
    in print: ServiceNow's tag "License and Service" is its "Subscription". `reports`: ticker
    -> text of the report."""
    texts = {ticker: _plain(text) for ticker, text in reports.items()}
    return [q for q in questions if _plain(q.part) in texts[q.ticker]]


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower().replace("&", " and ")))


def _american(text: str) -> str:
    return re.sub(r"\bU\.S\.|\bUS\b", "United States", text)


def _stated(text: str, question: Question, *, any_unit: bool = False) -> int:
    """How many of the question's figures the text gives."""
    return sum(states(text, v, question.unit, any_unit=any_unit) for v in question.answers)


def _more_exact(text: str, question: Question) -> bool:
    """A calculated 11.2% where the report prints a rounded 11%."""
    calculated = re.search(r"\nFormula: .*\nAnswer: (.+)", text)
    if not calculated or question.unit == "USD" or len(question.answers) != 1:
        return False
    printed = question.answers[0]
    decimals = len(f"{printed:g}".partition(".")[2])
    return any(
        round(number, decimals) == printed and shown not in SCALES
        for number, _, shown in amounts(calculated[1])[:1]
    )


def outcome(result: Result, question: Question) -> Outcome:
    if result.reason and not result.from_sec:
        declined = result.reason == "model_refused" or result.reason in _BEFORE_SEARCH
        return "declined" if declined else "withheld"
    if len(amounts(result.shown)) > _MOST_FIGURES and not result.from_sec:
        return "wrong"
    found = _stated(result.shown, question)
    if found == len(question.answers) or _more_exact(result.shown, question):
        return "right"
    return "one of two" if found else "wrong"


def cause(result: Result, question: Question) -> tuple[Cause, str]:
    """The first stage that failed, and what is known about it. Not for a right answer."""
    if not result.passages:
        if result.reason == "no_sources":
            return "search", "no passage found"
        return "reading", result.reason or "answered from SEC data for another item"
    if result.reason in _BEFORE_SEARCH:
        return "reading", str(result.reason)
    needed = len(question.answers)
    if result.reason and _stated(result.written, question, any_unit=True) == needed:
        return "check", result.reason
    if result.model_result and _stated(result.model_result, question, any_unit=True) == needed:
        return "calculator", "the model's own result was right"
    given = sum(any(holds(p, question, v) for p in result.passages) for v in question.answers)
    if given < needed:
        return "search", "one of the two figures is missing" if given else "figure not in passages"
    if result.reason == "model_refused":
        return "model", "declined"
    written = _stated(result.written or result.shown, question, any_unit=True)
    if written == needed:
        return "model", "right figure, wrong unit or sign"
    if written:
        return "model", "gave one of two figures without saying so"
    return "model", "another figure"


def summarize(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """For each kind of question: the outcomes, the causes, the route and the time."""
    kinds: dict[str, list[Mapping[str, Any]]] = {"all": []}
    for row in rows:
        kinds["all"].append(row)
        kinds.setdefault(row["kind"], []).append(row)
    return {kind: _summary(some) for kind, some in kinds.items() if some}


def _summary(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    outcomes = Counter(r["outcome"] for r in rows)
    shown = outcomes["right"] + outcomes["wrong"] + outcomes["one of two"]
    seconds = sorted(r["latency_ms"] / 1000 for r in rows)
    return {
        "questions": len(rows),
        "outcomes": dict(outcomes.most_common()),
        "shown": shown,
        "shown_right": round(outcomes["right"] / shown, 3) if shown else None,
        "causes": dict(Counter(r["cause"] for r in rows if r["cause"]).most_common()),
        "wrong_by_cause": dict(
            Counter(r["cause"] for r in rows if r["outcome"] in ("wrong", "one of two"))
        ),
        "without_model": sum(not r["written"] for r in rows if r["outcome"] == "right"),
        "median_s": round(seconds[len(seconds) // 2], 2),
        "p90_s": round(seconds[int(0.9 * (len(seconds) - 1))], 2),
    }
