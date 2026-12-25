"""One fiscal-year rule for filings, search labels, SEC figures and checks."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from finsight.sec.edgar import EdgarClient
from finsight.sec.facts import METRICS, select_facts
from finsight.sec.fiscal import fiscal_year_of
from finsight.sec.series import annual_values
from finsight.sec.xbrl_check import reported


@pytest.mark.parametrize(
    ("period_end", "year"),
    [
        ("2025-12-31", 2025),
        ("2025-12-28", 2025),  # 52/53-week year closing before December 31
        ("2023-01-01", 2022),  # Johnson & Johnson's fiscal 2022
        ("2021-01-03", 2020),  # Johnson & Johnson's fiscal 2020
        ("2026-01-31", 2026),  # Walmart's fiscal 2026
        ("2026-01-25", 2026),  # NVIDIA's fiscal 2026
        ("2025-09-27", 2025),
    ],
)
def test_fiscal_year_of(period_end: str, year: int) -> None:
    assert fiscal_year_of(period_end) == year


# (start, end, value in USD millions, filed), with made-up values: fiscal 2022 and
# 2023 of a 52/53-week company both end in calendar 2023.
YEARS = [
    ("2019-12-30", "2021-01-03", 200, "2021-02-22"),
    ("2021-01-04", "2022-01-02", 210, "2022-02-17"),
    ("2022-01-03", "2023-01-01", 220, "2023-02-16"),
    ("2023-01-02", "2023-12-31", 230, "2024-02-16"),
]


def facts(accession: str | None = None) -> dict[str, Any]:
    rows = [
        {
            "start": start,
            "end": end,
            "val": value * 1e6,
            "filed": filed,
            "form": "10-K",
            "accn": accession or filed,
        }
        for start, end, value, filed in YEARS
    ]
    return {"cik": 200406, "facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


def test_year_table_gives_each_52_53_week_year_its_own_value() -> None:
    points = annual_values(facts(), METRICS["revenue"], range(2020, 2024))
    assert [p.value_usd for p in points] == [200e6, 210e6, 220e6, 230e6]
    assert points[2].period_end == "2023-01-01"


def test_cross_check_accepts_only_the_value_of_that_year() -> None:
    assert reported(facts(), "total revenue", 2023) == (230e6,)
    assert reported(facts(), "total revenue", 2022) == (220e6,)


def test_training_and_test_facts_use_the_same_years() -> None:
    chosen = select_facts(facts("one-10-K"), "one-10-K")
    assert chosen[("revenue", 2022)] == 220e6
    assert chosen[("revenue", 2023)] == 230e6


def test_edgar_finds_the_report_of_the_asked_fiscal_year() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files/company_tickers.json":
            return httpx.Response(
                200, json={"0": {"cik_str": 200406, "ticker": "JNJ", "title": "J&J"}}
            )
        return httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "form": ["10-K"] * 3,
                        "accessionNumber": ["fy23", "fy22", "fy21"],
                        "primaryDocument": ["c.htm", "b.htm", "a.htm"],
                        "reportDate": ["2023-12-31", "2023-01-01", "2022-01-02"],
                    }
                }
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = EdgarClient("Test test@example.com", client=http, min_interval_s=0)
    # Before the shared rule, 2022 returned the fiscal 2021 report.
    for year in (2021, 2022, 2023):
        ref = client.find_10k("JNJ", year)
        assert (ref.fiscal_year, ref.accession) == (year, f"fy{year % 100}")
