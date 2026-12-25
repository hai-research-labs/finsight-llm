"""Cross-check of answer figures against SEC XBRL company facts."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest, Filters
from finsight.sec.series import SeriesLookup
from finsight.sec.xbrl_check import cross_check, explain, figure, figures, reported
from finsight.service import AnswerService, Passage


def duration(val: float, end: str, accn: str = "a1") -> dict[str, Any]:
    start = f"{int(end[:4]) - 1}{end[4:]}"
    return {"val": val, "start": start, "end": end, "form": "10-K", "accn": accn}


def instant(val: float, end: str) -> dict[str, Any]:
    return {"val": val, "end": end, "form": "10-K", "accn": "a1"}


FACTS: dict[str, Any] = {
    "cik": 1018724,
    "facts": {
        "us-gaap": {
            "AccountsPayableCurrent": {
                "units": {"USD": [instant(25_309e6, "2016-12-31"), instant(34_616e6, "2017-12-31")]}
            },
            "CostOfGoodsAndServicesSold": {
                "units": {"USD": [duration(111_934e6, "2017-12-31")]}
            },
            "NetIncomeLoss": {
                "units": {
                    "USD": [
                        duration(3_033e6, "2017-12-31"),
                        # Restated in a later report: either value is accepted.
                        duration(3_100e6, "2017-12-31", accn="a2"),
                        # A quarter, not the fiscal year: ignored.
                        {"val": 1_856e6, "start": "2017-10-01", "end": "2017-12-31",
                         "form": "10-K", "accn": "a1"},
                    ]
                }
            },
            "PaymentsToAcquirePropertyPlantAndEquipment": {
                "units": {"USD": [duration(11_955e6, "2017-12-31")]}
            },
        }
    },
}  # fmt: skip


def test_figure_needs_a_standard_item_year_and_unit() -> None:
    fig = figure("Accounts payable, FY2016", "$34,616 million")
    assert fig is not None and (fig.item, fig.year, fig.stated_usd) == (
        "accounts payable",
        2016,
        34_616e6,
    )
    assert figure("Accounts payable", "$34,616 million") is None  # no year
    assert figure("Accounts payable, FY2016", "34,616") is None  # no unit
    assert figure("Operating margin, FY2016", "$5 million") is None  # derived
    assert figure("Segment net income, FY2016", "$5 million") is None  # a part
    assert figure("Widgets shipped, FY2016", "$5 million") is None  # not standard


def test_figures_reads_inputs_and_plain_lookups() -> None:
    calc = (
        "Inputs:\nA = Accounts payable, FY2016: $34,616 million [Source 1]\n"
        "B = COGS, FY2017: $111,934 million [Source 3]\nFormula: A / B\nAnswer: 0.31 [Source 1]"
    )
    assert [label for _, label in figures(calc)] == ["Accounts payable, FY2016", "COGS, FY2017"]
    lookup = "Capital expenditure, FY2017: $11,955 million [Source 1]"
    [(fig, _)] = figures(lookup)
    assert fig is not None and fig.item == "capital expenditure"


def test_reported_takes_every_10k_value_of_the_fiscal_year() -> None:
    assert reported(FACTS, "net income", 2017) == (3_033e6, 3_100e6)
    assert reported(FACTS, "net income", 2016) == ()


def test_a_figure_from_the_wrong_year_fails() -> None:
    # Amazon FY2017 DPO on FinanceBench: the FY2017 payable written for both years.
    answer = (
        "Inputs:\nA = Accounts payable, FY2016: $34,616 million [Source 1]\n"
        "B = Accounts payable, FY2017: $34,616 million [Source 1]\n"
        "C = COGS, FY2017: $111,934 million [Source 3]\n"
        "Formula: 365 * ((A + B) / 2) / C\nAnswer: 112.88 [Source 1, Source 3]"
    )
    result = cross_check(answer, FACTS)
    assert not result.ok
    assert [m.figure.label for m in result.mismatches] == ["Accounts payable, FY2016"]
    assert len(result.checked) == 2
    message = explain(result, "Amazon.com, Inc.")
    assert "$34,616 million" in message and "$25,309 million" in message


@pytest.mark.parametrize(
    "answer",
    [
        "Net income, FY2017: $3,033 million [Source 1]",
        "Net income, FY2017: $3,100 million [Source 1]",  # the restated value
        "Net income, FY2017: $3.0 billion [Source 1]",  # rounded as written
        "Capital expenditure, FY2017: $(11,955) million [Source 1]",  # outflow sign
    ],
)
def test_matching_figures_pass(answer: str) -> None:
    result = cross_check(answer, FACTS)
    assert result.ok and len(result.checked) == 1


def test_figures_without_xbrl_values_are_left_unchecked() -> None:
    result = cross_check("Inventory, FY2017: $16,047 million [Source 1]", FACTS)
    assert result.ok and result.unchecked == 1 and not result.checked


class OnePassage:
    def __init__(self, text: str) -> None:
        self.text = text

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        return [Passage(self.text, "Amazon 10-K FY2017, Item 8")]


class FakeEdgar:
    def lookup(self, ticker: str) -> tuple[int, str]:
        return 1018724, "Amazon.com, Inc."

    def company_facts(self, cik: int) -> dict[str, Any]:
        return FACTS


class Broken(FakeEdgar):
    def company_facts(self, cik: int) -> dict[str, Any]:
        raise RuntimeError("SEC down")


PASSAGE = "Amazon net income for fiscal 2017 was $3,033 million, and in 2016 $2,371 million."
QUESTION = "What was Amazon's net income in FY2017?"


def service(reply: str, edgar: type[FakeEdgar] = FakeEdgar) -> AnswerService:
    lookup = SeriesLookup(edgar, lambda: {"AMZN": "AMAZON COM INC"})
    return AnswerService(
        FakeLLM(reply=reply), retriever=OnePassage(PASSAGE), series=lookup, xbrl_check=True
    )


def test_service_declines_a_figure_the_company_did_not_report() -> None:
    result = service("Net income, FY2017: $2,371 million [Source 1]").answer(
        AskRequest(question=QUESTION)
    )
    assert result.refused and result.reason == "xbrl_mismatch"
    assert "$3,033 million" in result.answer
    assert result.trace is not None
    assert {s.name: s.ok for s in result.trace.steps}["SEC cross-check"] is False


def test_service_shows_a_figure_that_matches() -> None:
    result = service("Net income, FY2017: $3,033 million [Source 1]").answer(
        AskRequest(question=QUESTION)
    )
    assert not result.refused
    assert result.trace is not None
    detail = {s.name: s.detail for s in result.trace.steps}["SEC cross-check"]
    assert detail.startswith("1 figure(s) match")


def test_service_keeps_the_answer_when_the_sec_is_unreachable() -> None:
    result = service("Net income, FY2017: $3,033 million [Source 1]", Broken).answer(
        AskRequest(question=QUESTION)
    )
    assert not result.refused


def test_item_ignores_period_words_the_model_writes() -> None:
    # The model writes "fiscal year 2025" in lookups, not only "FY2025".
    found = figure("Total revenue, fiscal year 2025", "$94,827 million")
    assert found is not None and found.item == "total revenue" and found.year == 2025
    assert figure("Revenue in fiscal 2024", "$1,000 million") is not None
    assert figure("Revenue growth, fiscal year 2025", "$1,000 million") is None
