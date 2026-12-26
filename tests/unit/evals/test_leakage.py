"""finsight.evals.leakage: each way a test question can have been seen is found."""

from __future__ import annotations

import pytest

from finsight.evals.breakdown import Question
from finsight.evals.leakage import Seen, report


def question(answer: float = 20_003e6) -> Question:
    return Question(
        id="NUE-2025-revenue-steel-mills",
        ticker="NUE",
        company="Nucor",
        kind="part",
        year=2025,
        item="revenue",
        part="Steel mills",
        question="What was Nucor's revenue in its Steel mills segment in fiscal 2025?",
        answers=(answer,),
        unit="USD",
    )


CLEAN = {"companies": 0, "reports": 0, "questions": 0, "figures": 0}


def test_nothing_in_common() -> None:
    seen = Seen(tickers={"AAPL"})
    seen.texts = ["Apple had revenue of $20,003 million.", "Nucor sold 120,003 tons and 20,003,5."]
    assert report([question()], ["0001-26-1"], seen) == CLEAN


@pytest.mark.parametrize(
    ("seen", "found"),
    [
        (Seen(tickers={"NUE"}), "companies"),
        (Seen(accessions={"0001-26-1"}), "reports"),
        (
            Seen(
                texts=["WHAT WAS Nucor\u2019s revenue in its Steel  mills segment in fiscal 2025?"]
            ),
            "questions",
        ),
        (Seen(texts=["Nucor: steel mills | $ | 20,003 | 18,734"]), "figures"),
        (Seen(texts=["Nucor: steel mills 20,003,000 (in thousands)"]), "figures"),
    ],
)
def test_each_kind_of_overlap_is_counted(seen: Seen, found: str) -> None:
    assert report([question()], ["0001-26-1"], seen) == {**CLEAN, found: 1}


def test_short_figures_are_not_compared() -> None:
    assert report([question(12e6)], [], Seen(texts=["Nucor has 12 mills"])) == CLEAN


def test_a_company_is_known_under_any_name_ticker_or_number() -> None:
    seen = Seen(tickers={"FB"}, ciks={1326801}, names={"facebook"})
    assert seen.company("FB", 1, ["Another Inc"])
    assert seen.company("META", 1326801, ["Meta Platforms, Inc."])
    assert seen.company("META", 2, ["Meta Platforms, Inc.", "FACEBOOK INC"])
    assert not seen.company("NUE", 73309, ["NUCOR CORP"])
