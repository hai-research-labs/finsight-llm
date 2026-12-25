"""Ratios calculated from SEC data, checked against figures worked out by hand."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest, AskResponse
from finsight.sec.formulas import read
from finsight.sec.ratios import _letter, calculate
from finsight.sec.series import SeriesLookup
from finsight.service import AnswerService

COMPANIES = {"NKE": "NIKE, Inc."}


def row(value: float, year: int, report: int, instant: bool = False) -> dict[str, Any]:
    """A figure in USD millions of a year, in the 10-K for the year `report`."""
    out = {"val": value * 1e6, "end": f"{year}-05-31", "form": "10-K"}
    out |= {"filed": f"{report}-07-20", "accn": f"0000320187-{report % 100}-000001"}
    return out if instant else out | {"start": f"{year - 1}-06-01"}


def tag(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"units": {"USD": list(rows)}}


FACTS: dict[str, Any] = {
    "cik": 320187,
    "facts": {
        "us-gaap": {
            "Revenues": tag(
                row(400, 2020, 2020),
                row(500, 2021, 2021),
                row(480, 2021, 2022),  # restated in the next report
                row(600, 2022, 2022),
            ),
            "GrossProfit": tag(row(100, 2020, 2020), row(200, 2021, 2021), row(300, 2022, 2022)),
            "CostOfGoodsAndServicesSold": tag(row(300, 2022, 2022)),
            "InventoryNet": tag(
                {**row(999, 2022, 2022, True), "end": "2022-02-28"},  # the end of a quarter
                row(50, 2021, 2022, True),
                row(70, 2022, 2022, True),
            ),
            "NetIncomeLoss": tag(row(-10, 2021, 2021), row(60, 2022, 2022)),
            "PaymentsOfDividends": tag(row(30, 2021, 2021), row(30, 2022, 2022)),
            "NetCashProvidedByUsedInOperatingActivities": tag(
                row(90, 2020, 2020), row(100, 2021, 2021), row(200, 2022, 2022)
            ),
            "PaymentsToAcquirePropertyPlantAndEquipment": tag(
                row(50, 2020, 2020), row(60, 2021, 2021), row(110, 2022, 2022)
            ),
            "ReceivablesNetCurrent": tag(row(90, 2021, 2022, True), row(110, 2022, 2022, True)),
            "AccountsPayableCurrent": tag(row(20, 2022, 2022, True)),
        }
    },
}


class FakeEdgar:
    def lookup(self, ticker: str) -> tuple[int, str]:
        return 320187, "NIKE, Inc."

    def company_facts(self, cik: int) -> dict[str, Any]:
        return FACTS


class Down(FakeEdgar):
    def company_facts(self, cik: int) -> dict[str, Any]:
        raise RuntimeError("SEC down")


def ask(question: str, edgar: type[FakeEdgar] = FakeEdgar, **request: Any) -> AskResponse:
    service = AnswerService(FakeLLM(reply="no"), series=SeriesLookup(edgar, lambda: COMPANIES))
    return service.answer(AskRequest(question=question, **request))


@pytest.mark.parametrize(
    ("question", "result"),
    [
        ("Nike inventory turnover 2022", "5.00"),  # 300 / 60
        ("Nike dividend payout ratio 2022", "50.0%"),
        ("Nike dividend payout ratio 2022, rounded to two decimal places", "50.00% (0.5000)"),
        ("Nike average gross margin 2020 to 2022", "38.3%"),  # 25%, 40%, 50%
        ("Nike average revenue 2020 to 2022", "$500 million"),  # as first reported
        ("Nike average revenue 2020 to 2022 in USD billions", "$0.50 billion"),
        ("Nike revenue CAGR 2020 to 2022", "22.5%"),  # (600 / 400) ** 0.5 - 1
        ("Nike gross margin for the year ended May 31, 2022", "50.0%"),
        ("Nike gross margin for the year ended 2022-05-31", "50.0%"),
        ("Nike free cash flow growth 2022", "125.0%"),  # 40 to 90
        ("Nike free cash flow CAGR 2020 to 2022", "50.0%"),  # 40 to 90 in two years
        ("Nike average free cash flow 2020 to 2022", "$57 million"),  # 40, 40, 90
        ("Nike change in free cash flow margin 2021 to 2022", "7.0 percentage points"),  # 8%, 15%
        ("Nike days sales outstanding 2022", "60.83"),  # 365 * 100 / 600
    ],
)
def test_result(question: str, result: str) -> None:
    reply = ask(question)
    assert reply.calculation is not None, reply.answer
    assert reply.calculation.result == result
    assert reply.verification == "sec_verified" and not reply.refused


def test_figures_of_one_report_are_used_together() -> None:
    """The growth in the 2022 report compares with 2021 as restated there: 600 / 480."""
    reply = ask("What was Nike's revenue growth in 2022?")
    assert reply.calculation is not None
    assert reply.calculation.inputs == {
        "A": "Total revenue, FY2022: $600 million",
        "B": "Total revenue, FY2021: $480 million",
    }
    assert reply.calculation.formula == "(A - B) / B * 100"
    assert reply.calculation.result == "25.0%"
    assert [f.filed for f in reply.calculation.filings] == ["2022-07-20"]
    assert reply.calculation.filings[0].url == (
        "https://www.sec.gov/Archives/edgar/data/320187/000032018722000001/"
    )


def test_table_of_a_ratio_with_a_missing_year() -> None:
    reply = ask("Nike gross margin from 2019 to 2022")
    assert reply.series is not None and reply.series.unit == "pct"
    assert [p.ratio for p in reply.series.points] == [None, 25.0, 40.0, 50.0]
    assert "FY2022: 50.0%" in reply.answer and "FY2019: not reported" in reply.answer


@pytest.mark.parametrize(
    "question",
    [
        "Nike current ratio 2022",  # no such figures filed
        "Nike average gross margin 2018 to 2022",  # 2018 and 2019 are missing
        "What was Nike's net income growth in 2022?",  # from a loss
        "Nike dividend payout ratio 2021",  # of a loss
        "Nike retention ratio 2021",
        "Nike gross margin for the year ended 2022-12-31",
        "Nike gross margin for the year ended December 31, 2022",  # its year ended in May
    ],
)
def test_no_result_from_a_part_of_the_figures(question: str) -> None:
    query = read(question, "NKE", COMPANIES)
    assert query is not None and calculate(query, FACTS) is None
    assert ask(question).calculation is None


def test_the_report_is_read_when_the_sec_cannot_be_reached() -> None:
    assert ask("Nike inventory turnover 2022", Down).verification != "sec_verified"


def test_pasted_text_is_not_answered_from_sec_data() -> None:
    reply = ask("Nike inventory turnover 2022", context="Inventory | 10 | 20\nCost of sales | 5")
    assert reply.verification != "sec_verified"


def test_total_receivables_are_named_as_such() -> None:
    calculation = ask("Nike days sales outstanding 2022").calculation
    assert calculation is not None
    assert calculation.inputs["A"] == "Total receivables, FY2021: $90.0 million"


def test_letters_after_z() -> None:
    assert [_letter(i) for i in (0, 25, 26, 27)] == ["A", "Z", "A2", "B2"]
