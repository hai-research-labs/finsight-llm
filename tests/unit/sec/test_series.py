"""Multi-year questions answered from SEC XBRL company facts."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest
from finsight.sec.facts import METRICS
from finsight.sec.series import SeriesLookup, annual_values, detect_metric, parse_range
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
        ("What was Walmart's total revenue from 2018 to 2026?", (2018, 2026)),
        ("Net income between FY2015 and FY2020", (2015, 2020)),
        ("revenue 2026-2018", (2018, 2026)),
        ("Total revenue from 2020 to 2022", (2020, 2022)),
        ("Revenue in 2026 and 2026", None),  # one year is not a range
        ("What was revenue in fiscal 2026?", None),
    ],
)
def test_parse_range(question: str, expected: tuple[int, int] | None) -> None:
    assert parse_range(question) == expected


@pytest.mark.parametrize(
    ("question", "key"),
    [
        ("total revenue from 2018 to 2026", "revenue"),
        ("net sales", "revenue"),
        ("profit over the years", "net_income"),
        ("gross profit", "gross_profit"),
        ("operating income", "operating_income"),
        ("total current assets", "current_assets"),
        ("cash from operating activities", "operating_cash_flow"),
        ("gross margin", None),  # a ratio, left to the model
        ("revenue growth", None),
        ("risk factors", None),
    ],
)
def test_detect_metric(question: str, key: str | None) -> None:
    assert detect_metric(question) == key


def test_annual_values_original_report_tag_switch_and_gaps() -> None:
    points = annual_values(FACTS, METRICS["revenue"], 2018, 2021)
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
    assert q is not None and (q.ticker, q.metric_key, q.start, q.end) == (
        "WMT",
        "revenue",
        2018,
        2021,
    )
    assert s.match("Revenue of Walmart and Apple from 2018 to 2021") is None
    assert s.match("Revenue of Nike from 2018 to 2021") is None


def test_one_year_not_held_is_answered_from_sec_figures() -> None:
    held = {"WMT": {2026}, "AAPL": {2026}}
    s = SeriesLookup(FakeEdgar, lambda: {"WMT": "Walmart Inc.", "AAPL": "Apple Inc."}, lambda: held)
    q = s.match("apple revenue in 2017")
    assert q is not None and (q.ticker, q.start, q.end) == ("AAPL", 2017, 2017)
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


def test_service_falls_back_when_the_sec_is_unreachable() -> None:
    service = AnswerService(FakeLLM(), series=lookup(Broken))
    result = service.answer(
        AskRequest(question="What was Walmart's total revenue from 2018 to 2021?")
    )
    assert result.series is None
    assert result.trace is not None
    steps = {s.name: s for s in result.trace.steps}
    assert steps["SEC figures"].ok is False
