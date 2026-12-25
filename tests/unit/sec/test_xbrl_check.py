"""Cross-check of answer figures against SEC XBRL company facts."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest, Filters
from finsight.sec.asked import Asked
from finsight.sec.series import SeriesLookup
from finsight.sec.xbrl_check import (
    check_asked,
    cross_check,
    explain,
    explain_asked,
    figure,
    figures,
    filed_values,
    reported,
)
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
            "Revenues": {
                "units": {
                    "USD": [duration(135_987e6, "2016-12-31"), duration(177_866e6, "2017-12-31")]
                }
            },
            "OperatingIncomeLoss": {"units": {"USD": [duration(-4_106e6, "2017-12-31")]}},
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
    assert detail == "$3,033 million matches the net income AMZN filed for fiscal 2017"
    assert result.verification == "sec_verified"


def test_service_keeps_the_answer_when_the_sec_is_unreachable() -> None:
    result = service("Net income, FY2017: $3,033 million [Source 1]", Broken).answer(
        AskRequest(question=QUESTION)
    )
    assert not result.refused
    assert result.verification == "in_source"


def test_an_answer_the_sec_could_not_confirm_is_not_stored() -> None:
    app = service("Net income, FY2017: $3,033 million [Source 1]", Broken)
    app.cache_size = 8
    request = AskRequest(question=QUESTION)
    app.answer(request)
    assert app.series is not None
    app.series.edgar = FakeEdgar
    app.series._client = None
    again = app.answer(request)
    assert not again.cached and again.verification == "sec_verified"


def test_an_item_not_compared_with_the_sec_is_labelled_so() -> None:
    result = service("Net income, FY2017: $3,033 million [Source 1]").answer(
        AskRequest(question="What was Amazon's net income from cloud services in FY2017?")
    )
    assert not result.refused and result.verification == "in_source"


def test_a_failed_check_is_withheld_and_a_refusal_has_no_label() -> None:
    wrong = service("Net income, FY2017: $2,371 million [Source 1]")
    assert wrong.answer(AskRequest(question=QUESTION)).verification == "withheld"
    nothing = service("Insufficient verified data in the provided sources.")
    assert nothing.answer(AskRequest(question=QUESTION)).verification is None


NOT_FOUND = "Insufficient verified data in the provided sources."


def test_a_value_not_found_in_the_passages_is_given_from_the_sec_data() -> None:
    result = service(NOT_FOUND).answer(AskRequest(question=QUESTION))
    assert result.refused and result.reason == "model_refused" and result.from_sec
    assert "For net income in fiscal 2017" in result.answer
    assert "reported $3,033 million to the SEC" in result.answer


def test_the_filed_value_replaces_a_figure_of_another_year() -> None:
    result = service("Net income, FY2016: $2,371 million [Source 1]").answer(
        AskRequest(question=QUESTION)
    )
    assert result.refused and result.reason == "other_year" and result.from_sec
    assert "reported $3,033 million to the SEC" in result.answer
    assert "2,371" not in result.answer and result.verification is None


@pytest.mark.parametrize(
    "question",
    [
        "What was Amazon's US net income in FY2017?",  # a part of the company
        "What was Amazon's net income?",  # no year
        "What was Amazon's inventory in FY2017?",  # not in the SEC data of this test
    ],
)
def test_no_value_is_given_when_the_question_is_not_certain(question: str) -> None:
    result = service(NOT_FOUND).answer(AskRequest(question=question))
    assert result.refused and not result.from_sec and "to the SEC" not in result.answer


def test_not_found_is_not_stored_when_the_sec_is_unreachable() -> None:
    app = service(NOT_FOUND, Broken)
    app.cache_size = 8
    first = app.answer(AskRequest(question=QUESTION))
    assert first.refused and not first.from_sec
    assert not app.answer(AskRequest(question=QUESTION)).cached


def test_the_ticker_filter_names_the_company() -> None:
    result = service("Net income, FY2017: $3,033 million [Source 1]").answer(
        AskRequest(question="What was net income in FY2017?", filters=Filters(ticker="AMZN"))
    )
    assert result.verification == "sec_verified"


def test_the_year_filter_counts_as_the_year_asked() -> None:
    app = service("Net income, FY2017: $3,033 million [Source 1]")
    question = "What was Amazon's net income?"
    other = app.answer(AskRequest(question=question, filters=Filters(year=2016)))
    assert other.verification == "in_source"
    same = app.answer(AskRequest(question=question, filters=Filters(year=2017)))
    assert same.verification == "sec_verified"


# ---- the final figure against the item asked for


def calc(formula: str, result: str) -> str:
    return (
        "Inputs:\nA = Net income, FY2017: $3,033 million [Source 1]\n"
        "B = Total revenue, FY2017: $177,866 million [Source 1]\n"
        f"Formula: {formula}\nAnswer: {result} [Source 1]"
    )


@pytest.mark.parametrize(
    ("key", "answer", "ok"),
    [
        ("capex", "Capital expenditure, FY2017: $11,955 million [Source 1]", True),
        ("capex", "Capital expenditure, FY2017: $(11,955) million [Source 1]", True),
        ("capex", "Capital expenditure, FY2017: $11.96 billion [Source 1]", True),
        # The equipment owned instead of the money spent on it.
        ("capex", "Property and equipment, 2017: $48,866 million [Source 1]", False),
        ("net_margin", calc("A / B * 100", "1.7%"), True),
        ("net_margin", calc("B / A * 100", "5,864.4%"), False),  # upside down
        ("revenue_growth", "Net sales, 2017: $177,866 million [Source 1]", False),
        ("revenue_growth", "Revenue growth, 2017: 30.8% [Source 1]", True),
        # A loss must be shown as one.
        ("operating_income", "Operating income, 2017: $4,106 million [Source 1]", False),
        ("operating_income", "Operating loss, 2017: $4,106 million [Source 1]", True),
        ("operating_margin", "Operating margin, 2017: 2.3% [Source 1]", False),
        ("operating_margin", "Operating margin, 2017: -2.3% [Source 1]", True),
        # And a profit or a rise must not be shown as a loss or a fall.
        ("net_income", "Net loss, FY2017: $3,033 million [Source 1]", False),
        ("net_income", "Net income, FY2017: $(3,033) million [Source 1]", False),
        ("net_income", "Net income (loss), FY2017: $3,033 million [Source 1]", True),
        # A smaller profit is still a profit: a fall makes only growth negative.
        ("net_income", "Net income decreased to $3,033 million in 2017 [Source 1]", True),
        ("net_income", "$3,033 million in 2017, down from the prior year [Source 1]", True),
        ("revenue_growth", "Revenue growth, 2017: -30.8% [Source 1]", False),
        ("revenue_growth", "Revenue decreased 30.8% in 2017 [Source 1].", False),
        # The answer says it is about another year.
        ("revenue", "Total revenue, FY2016: $177,866 million [Source 1]", None),
        # Not comparable: no unit, two results, or nothing filed.
        ("capex", "Capital expenditure, FY2017: 11,955 [Source 1]", None),
        ("capex", "Net income: $3,033 million [Source 1]\nCapex: $11,955 million [Source 1]", None),
        ("inventory", "Inventory, FY2017: $16,047 million [Source 1]", None),
    ],
)
def test_the_result_is_compared_with_the_item_asked_for(
    key: str, answer: str, ok: bool | None
) -> None:
    result = check_asked(Asked(key, 2017), answer, FACTS)
    assert (result.ok if result else None) is ok


def test_the_year_of_the_answer_counts_when_the_question_has_none() -> None:
    asked = Asked("revenue", None)
    result = check_asked(asked, "Total revenue, FY2016: $135,987 million [Source 1]", FACTS)
    assert result is not None and result.ok and result.year == 2016
    assert check_asked(asked, "Total revenue: $135,987 million [Source 1]", FACTS) is None


def test_the_message_gives_the_filed_value() -> None:
    wrong = check_asked(Asked("capex", 2017), "PP&E, 2017: $48,866 million [Source 1]", FACTS)
    assert wrong is not None
    message = explain_asked(wrong, "Amazon")
    assert "($48,866 million)" in message
    assert "capital expenditure in fiscal 2017, Amazon reported $11,955 million" in message
    ratio = check_asked(Asked("net_margin", 2017), calc("B / A * 100", "5,864.4%"), FACTS)
    assert ratio is not None and "give 1.7%" in explain_asked(ratio, "Amazon")


def test_a_restated_value_comes_after_the_first() -> None:
    assert filed_values(FACTS, "net_income", 2017) == (3_033e6, 3_100e6)


def test_item_ignores_period_words_the_model_writes() -> None:
    # The model writes "fiscal year 2025" in lookups, not only "FY2025".
    found = figure("Total revenue, fiscal year 2025", "$94,827 million")
    assert found is not None and found.item == "total revenue" and found.year == 2025
    assert figure("Revenue in fiscal 2024", "$1,000 million") is not None
    assert figure("Revenue growth, fiscal year 2025", "$1,000 million") is None
