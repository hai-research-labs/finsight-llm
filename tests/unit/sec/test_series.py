"""Multi-year questions answered from SEC XBRL company facts."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest
from finsight.sec.facts import METRICS
from finsight.sec.series import SeriesLookup, annual_values, item_over_years, parse_years
from finsight.service import AnswerService


def row(val: float, end: str, filed: str, accn: str, start: str | None = "auto") -> dict[str, Any]:
    if start == "auto":
        start = f"{int(end[:4]) - 1}{end[4:]}"
    r = {"val": val, "end": end, "filed": filed, "accn": accn, "form": "10-K"}
    if start:
        r["start"] = start
    return r


FACTS: dict[str, Any] = {
    "cik": 104169,
    "facts": {
        "us-gaap": {
            "Revenues": {
                "units": {
                    "USD": [
                        row(500e9, "2018-01-31", "2018-03-30", "0000104169-18-000028"),
                        # The same year restated in the next report: the original wins.
                        row(501e9, "2018-01-31", "2019-03-28", "0000104169-19-000016"),
                        row(514e9, "2019-01-31", "2019-03-28", "0000104169-19-000016"),
                        # A quarter, not a fiscal year: ignored.
                        row(130e9, "2019-01-31", "2019-03-28", "x", start="2018-11-01"),
                    ]
                }
            },
            # The company switched tags in 2020.
            "RevenueFromContractWithCustomerExcludingAssessedTax": {
                "units": {"USD": [row(524e9, "2020-01-31", "2020-03-20", "0000104169-20-000011")]}
            },
        }
    },
}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was Walmart's total revenue from 2018 to 2026?", tuple(range(2018, 2027))),
        ("Net income between FY2015 and FY2020", (2015, 2016, 2017, 2018, 2019, 2020)),
        ("revenue 2022-2020", (2020, 2021, 2022)),
        ("Total revenue from 2020 to 2022", (2020, 2021, 2022)),
        # A list asks for its own years, not for those between them.
        ("Total revenue in fiscal 2001 ans 2022?", (2001, 2022)),
        ("Revenue in 2018 and 2022", (2018, 2022)),
        ("Revenue in FY2022, FY2018 and fiscal year 2020", (2018, 2020, 2022)),
        ("Revenue 2021 vs 2022", (2021, 2022)),
        ("Revenue in 2018 for the parent and in 2022", None),
        ("Revenue from 1950 to 2022", None),  # too many years
        ("Revenue in 2026 and 2026", None),  # one year is not a range
        ("What was revenue in fiscal 2026?", None),
    ],
)
def test_parse_years(question: str, expected: tuple[int, ...] | None) -> None:
    assert parse_years(question) == expected


@pytest.mark.parametrize(
    ("question", "key"),
    [
        ("Walmart's total revenue from 2018 to 2026", "revenue"),
        ("walmart net sales 2018 to 2022", "revenue"),
        ("walmart profit over the years 2018 to 2022", "net_income"),
        ("walmart gross profit 2018 and 2022", "gross_profit"),
        ("total current assets of Walmart, 2018 to 2022", "current_assets"),
        ("walmart cash from operating activities 2018-2022", "operating_cash_flow"),
        ("walmart cost of sales 2018 to 2022", "cogs"),  # was read as sales
        ("walmart R&D 2018 to 2022", "rnd"),
        ("walmart dividends 2018 to 2022", "dividends"),
        ("show me how walmart revenue developed from 2018 to 2022", "revenue"),
        ("plot walmart capex for each year between 2018 and 2022", "capex"),
        ("can u explain revenue of walmart in 2018", "revenue"),
        # A part of the company, or another item: not the company's total.
        ("walmart e-commerce sales 2018 to 2022", None),
        ("walmart revenue in China 2018 to 2022", None),
        ("walmart US net income 2018 to 2022", None),
        ("walmart deferred revenue 2018 to 2022", None),
        ("walmart total debt and cash 2018 to 2022", None),
        ("walmart dividends per share 2018 to 2022", None),
        ("why did walmart revenue fall from 2018 to 2019", None),
        ("walmart gross margin 2018 to 2022", None),  # a ratio, left to the model
        ("walmart revenue growth 2018 to 2022", None),
        ("walmart risk factors 2018 to 2022", None),
    ],
)
def test_item_over_years(question: str, key: str | None) -> None:
    assert item_over_years(question, "WMT", {"WMT": "Walmart Inc."}) == key


def test_annual_values_original_report_tag_switch_and_gaps() -> None:
    points = annual_values(FACTS, METRICS["revenue"], range(2018, 2022))
    assert [p.value_usd for p in points] == [500e9, 514e9, 524e9, None]
    assert points[0].filing_url == (
        "https://www.sec.gov/Archives/edgar/data/104169/000010416918000028/"
    )
    assert points[0].filed == "2018-03-30"


class FakeEdgar:
    calls = 0

    def lookup(self, ticker: str) -> tuple[int, str]:
        return 104169, "Walmart Inc."

    def company_facts(self, cik: int) -> dict[str, Any]:
        FakeEdgar.calls += 1
        return FACTS


class Broken(FakeEdgar):
    def company_facts(self, cik: int) -> dict[str, Any]:
        raise RuntimeError("SEC down")


def lookup(edgar: type[FakeEdgar] = FakeEdgar) -> SeriesLookup:
    return SeriesLookup(edgar, lambda: {"WMT": "Walmart Inc.", "AAPL": "Apple Inc."})


def test_match_needs_one_known_company() -> None:
    s = lookup()
    q = s.match("What was Walmart's total revenue from 2018 to 2021?")
    assert q is not None
    assert (q.ticker, q.metric_key, q.years) == ("WMT", "revenue", (2018, 2019, 2020, 2021))
    assert s.match("Revenue of Walmart and Apple from 2018 to 2021") is None
    assert s.match("Revenue of Nike from 2018 to 2021") is None


def test_one_year_not_held_is_answered_from_sec_figures() -> None:
    held = {"WMT": {2026}, "AAPL": {2026}}
    s = SeriesLookup(FakeEdgar, lambda: {"WMT": "Walmart Inc.", "AAPL": "Apple Inc."}, lambda: held)
    q = s.match("apple revenue in 2017")
    assert q is not None and (q.ticker, q.years) == ("AAPL", (2017,))
    # The FY2026 report covers 2026 and 2025: those go to the report, as before.
    assert s.match("apple revenue in 2025") is None
    assert s.match("apple revenue in 2026") is None
    assert s.match("Apple's gross margin in 2017") is None  # not a single XBRL item
    assert lookup().match("apple revenue in 2017") is None  # no year list: off


def test_facts_are_cached() -> None:
    s = lookup()
    FakeEdgar.calls = 0
    q = s.match("Walmart revenue 2018 to 2021")
    assert q is not None
    s.fetch(q)
    s.fetch(q)
    assert FakeEdgar.calls == 1


def test_service_answers_a_range_without_the_model() -> None:
    llm = FakeLLM(reply="should not be called")
    service = AnswerService(llm, series=lookup())
    result = service.answer(
        AskRequest(question="What was Walmart's total revenue from 2018 to 2021?")
    )
    assert not result.refused and result.series is not None
    assert "FY2018: $500,000 million" in result.answer
    assert "FY2021: not reported in a 10-K" in result.answer
    assert result.trace is not None
    assert [s.name for s in result.trace.steps] == ["input checks", "SEC figures"]


def test_a_list_of_years_gives_those_years_and_says_which_are_missing() -> None:
    service = AnswerService(FakeLLM(reply="should not be called"), series=lookup())
    result = service.answer(AskRequest(question="Walmart's total revenue in fiscal 2001 ans 2020?"))
    assert result.series is not None
    assert [p.fiscal_year for p in result.series.points] == [2001, 2020]
    assert "fiscal 2001 and 2020" in result.answer
    assert "FY2001: not available: the SEC's figure data starts around 2009" in result.answer
    assert "FY2020: $524,000 million" in result.answer


def test_service_falls_back_when_the_sec_is_unreachable() -> None:
    service = AnswerService(FakeLLM(), series=lookup(Broken))
    result = service.answer(
        AskRequest(question="What was Walmart's total revenue from 2018 to 2021?")
    )
    assert result.series is None
    assert result.trace is not None
    steps = {s.name: s for s in result.trace.steps}
    assert steps["SEC figures"].ok is False
