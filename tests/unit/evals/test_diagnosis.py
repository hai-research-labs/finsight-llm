"""finsight.evals.diagnosis: what became of a question, and the first stage that failed."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.evals.breakdown import Question
from finsight.evals.diagnosis import Result, cause, names_printed, outcome, states, summarize

TABLE = (
    "(in millions) | 2025 | 2024\nSteel mills | $ | 9,400 | $ | 8,100\nRaw materials | 210 | 190"
)


def ask(**changes: Any) -> Question:
    values: dict[str, Any] = {
        "id": "NUE-1", "ticker": "NUE", "company": "Nucor", "kind": "part", "year": 2025,
        "item": "revenue", "part": "Steel Mills", "question": "?", "answers": (9.4e9,),
        "unit": "USD",
    }  # fmt: skip
    return Question(**{**values, **changes})


def answer(shown: str = "", reason: str | None = None, **more: Any) -> Result:
    return Result(shown, reason, **{"written": shown, "passages": [TABLE], **more})


@pytest.mark.parametrize(
    ("text", "value", "unit", "expected"),
    [
        ("Revenue, fiscal year 2025: $9,400 million [Source 1]", 9.4e9, "USD", True),
        ("Revenue was $9.4 billion", 9.4e9, "USD", True),
        ("Revenue was $9,400", 9.4e9, "USD", False),  # the unit is missing
        ("Revenue was $8,100 million", 9.4e9, "USD", False),
        ("The loss was $56 million", -56e6, "USD", True),
        ("Operating income: $(56) million", -56e6, "USD", True),
        ("Operating income: $56 million", -56e6, "USD", False),
        ("Operating margin: 38.6%", 38.6, "percent", True),
        ("Operating margin: $38.6 million", 38.6, "percent", False),
        ("Shipments: 18,118 thousand", 18118, "as printed", True),
        ("Shipments: 18.1 million", 18118, "as printed", True),
        ("Shipments: 17,000", 18118, "as printed", False),
    ],
)
def test_a_figure_counts_with_its_unit_and_sign(
    text: str, value: float, unit: str, expected: bool
) -> None:
    assert states(text, value, unit) is expected


def test_what_the_visitor_saw() -> None:
    q = ask()
    assert outcome(answer("Revenue: $9,400 million"), q) == "right"
    assert outcome(answer("Revenue: $8,100 million"), q) == "wrong"
    assert outcome(answer("Not found.", "model_refused"), q) == "declined"
    assert outcome(answer("Not shown.", "other_year"), q) == "withheld"
    # Declined by the model, but the figure from the SEC data was shown instead.
    assert outcome(answer("$9,400 million", "model_refused", from_sec=True), q) == "right"
    # A copy of the table does not say which figure is meant.
    assert outcome(answer("$9,400, $8,100, $210, $190 million and $9,400 million"), q) == "wrong"


def test_an_unclear_question_needs_both_figures() -> None:
    q = ask(kind="ambiguous", answers=(9.4e9, 8.1e9))
    assert outcome(answer("$9,400 million with and $8,100 million without transfers"), q) == "right"
    one = answer("Revenue: $9,400 million")
    assert outcome(one, q) == "one of two"
    assert cause(one, q) == ("model", "gave one of two figures without saying so")


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (answer("Total revenue: $30,000 million", written="", passages=[]), "reading"),
        (answer("Which margin?", "ambiguous", written="", passages=[]), "reading"),
        (answer("Not found.", "no_sources", written="", passages=[]), "search"),
        (answer("Revenue: $8,100 million", passages=["Raw materials | 210 | 190"]), "search"),
        (answer("Revenue: $8,100 million"), "model"),
        (answer("Not found.", "model_refused"), "model"),
        (answer("Revenue: $9,400"), "model"),
        (answer("Withheld.", "other_year", written="Revenue: $9,400 million"), "check"),
        (answer("Withheld.", "other_year", written="Revenue: $8,100 million"), "model"),
        (answer("Answer: $9 million", model_result="$9,400 million"), "calculator"),
    ],
)
def test_the_first_stage_that_failed_is_the_cause(result: Result, expected: str) -> None:
    assert cause(result, ask())[0] == expected


def test_the_passage_must_name_the_part_and_not_only_hold_the_number() -> None:
    other = answer("Revenue: $1 million", passages=["Pension assets | 9,400"])
    assert cause(other, ask())[0] == "search"
    short = answer("Goodwill: $1 million", passages=["Rail | 80"])
    assert cause(short, ask(part="Rail Operations", answers=(80e6,)))[0] == "model"
    states_ = answer("Revenue: $1 million", passages=["U.S. | 2,579"])
    assert cause(states_, ask(part="the United States", answers=(2.579e9,)))[0] == "model"


def test_a_lone_digit_is_no_sign_of_a_large_figure() -> None:
    q = ask(answers=(2.834e9,))
    assert (
        cause(answer("No.", "model_refused", passages=["Steel mills: 3 of 10"]), q)[0] == "search"
    )
    text = "Steel mills had sales of $2.8 billion"
    assert cause(answer("No.", "model_refused", passages=[text]), q)[0] == "model"


def test_a_calculated_figure_may_be_more_exact_than_the_printed_one() -> None:
    q = ask(item="R&D share", part="", unit="percent", answers=(11.0,))
    shown = "Inputs:\nA = 1,360\nB = 12,156\nFormula: A / B * 100\nAnswer: {}% [Source 1]"
    assert outcome(answer(shown.format(11.2)), q) == "right"
    assert outcome(answer(shown.format(11.6)), q) == "wrong"
    assert outcome(answer("R&D share: 11.2% [Source 1]"), q) == "wrong"


def test_names_that_the_report_does_not_print_are_not_scored() -> None:
    printed, tag_only = ask(part="R&D Services"), ask(id="2", part="License and Service")
    discussion = ask(id="3", kind="discussion", part="")
    kept = names_printed([printed, tag_only, discussion], {"NUE": "R & D services | Subscription"})
    assert [q.id for q in kept] == ["NUE-1", "3"]


def test_the_summary_counts_shown_answers_and_causes() -> None:
    row = {"kind": "part", "cause": None, "written": "", "latency_ms": 200}
    rows = [
        {**row, "outcome": "right"},
        {**row, "outcome": "wrong", "cause": "model", "written": "x", "latency_ms": 900},
        {**row, "outcome": "declined", "cause": "search", "written": "x", "latency_ms": 900},
    ]
    all_ = summarize(rows)["all"]
    assert (all_["shown"], all_["shown_right"], all_["without_model"]) == (2, 0.5, 1)
    assert all_["causes"] == {"model": 1, "search": 1}
    assert all_["wrong_by_cause"] == {"model": 1}
