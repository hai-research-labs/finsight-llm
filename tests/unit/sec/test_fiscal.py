"""One fiscal-year rule for filings, search labels, SEC figures and checks."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from finsight.sec.edgar import EdgarClient
from finsight.sec.facts import METRICS, select_facts
from finsight.sec.fiscal import fiscal_year_of, named_after_start, year_end_note
from finsight.sec.series import annual_values
from finsight.sec.xbrl_check import reported
from finsight.sec.years import other_years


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


# Years that end around January 31, with made-up values, and the name that each 10-K files.
RETAIL_YEARS = [
    ("2020-02-02", "2021-01-30", 200, "2021-03-26"),
    ("2021-01-31", "2022-01-29", 210, "2022-03-25"),
    ("2022-01-30", "2023-01-28", 220, "2023-03-24"),
]


def retail_facts(*names: int) -> dict[str, Any]:
    """Each 10-K holds its own year and, under the same name, the year before."""
    rows, balances = [], []
    for i, name in enumerate(names):
        filed = RETAIL_YEARS[i][3]
        report = {"filed": filed, "form": "10-K", "accn": filed, "fy": name}
        for start, end, value, _ in RETAIL_YEARS[max(0, i - 1) : i + 1]:
            rows.append({"start": start, "end": end, "val": value * 1e6, **report})
            balances.append({"end": end, "val": value * 5e6, **report})
    items = {
        "Revenues": rows,
        "NetCashProvidedByUsedInOperatingActivities": rows,
        "Assets": balances,
    }
    return {
        "cik": 1403568,
        "facts": {"us-gaap": {tag: {"units": {"USD": r}} for tag, r in items.items()}},
    }


@pytest.mark.parametrize(
    ("names", "years"),
    [
        ((2020, 2021, 2022), [2020, 2021, 2022]),  # Ulta Beauty: after the year it began in
        ((2021, 2022, 2023), [2021, 2022, 2023]),  # Walmart: after the year it ends in
        ((2020, 2022, 2023), [2021, 2022, 2023]),  # Best Buy: one report with a wrong name
    ],
)
def test_a_year_ending_in_january_has_the_companys_own_name(
    names: tuple[int, ...], years: list[int]
) -> None:
    data = retail_facts(*names)
    for item, factor in (("revenue", 1e6), ("total_assets", 5e6)):
        points = annual_values(data, METRICS[item], range(2019, 2025))
        assert [(p.fiscal_year, p.value_usd) for p in points if p.known] == list(
            zip(years, (200 * factor, 210 * factor, 220 * factor), strict=True)
        )


def test_the_companys_naming_does_not_move_other_years() -> None:
    assert fiscal_year_of("2026-01-31", after_start=True) == 2025
    assert fiscal_year_of("2025-12-31", after_start=True) == 2025
    assert fiscal_year_of("2023-01-01", after_start=True) == 2022
    assert fiscal_year_of("2025-09-27", after_start=True) == 2025
    assert not named_after_start(facts()["facts"]["us-gaap"])


def test_the_reader_is_told_when_such_a_year_ended() -> None:
    assert year_end_note("2026-01-31") == " (ended January 31, 2026)"
    assert year_end_note("2025-12-31") == year_end_note("2023-01-01") == year_end_note(None) == ""


def test_a_date_in_an_answer_can_carry_either_name() -> None:
    answer = "Revenue, year ended January 31, 2026: $12,393 million [Source 1]"
    assert not other_years("Ulta revenue in fiscal 2025", answer)
    assert not other_years("Walmart revenue in fiscal 2026", answer)
    assert other_years("Ulta revenue in fiscal 2023", answer)


@pytest.mark.parametrize(
    ("names", "year"), [((2020, 2021, 2022), 2022), ((2021, 2022, 2023), 2023)]
)
def test_edgar_labels_a_report_with_the_companys_own_name(
    names: tuple[int, ...], year: int
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/files/company_tickers.json":
            row = {"cik_str": 1403568, "ticker": "ULTA", "title": "Ulta Beauty, Inc."}
            return httpx.Response(200, json={"0": row})
        if "companyfacts" in request.url.path:
            return httpx.Response(200, json=retail_facts(*names))
        recent = {
            "form": ["10-K"],
            "accessionNumber": ["2023-03-24"],
            "primaryDocument": ["a.htm"],
            "reportDate": ["2023-01-28"],
        }
        return httpx.Response(200, json={"filings": {"recent": recent}})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = EdgarClient("Test test@example.com", client=http, min_interval_s=0)
    assert client.find_10k("ULTA").fiscal_year == year
    assert client.find_10k("ULTA", year).accession == "2023-03-24"
