"""Which SEC tag holds the company's total (finsight.sec.totals), and that the table, the
cross-check and the reference values all use the same answer."""

from __future__ import annotations

from typing import Any

import pytest

from finsight.sec.facts import METRICS, select_facts
from finsight.sec.series import annual_values
from finsight.sec.totals import RESEARCH, REVENUE, annual
from finsight.sec.xbrl_check import cross_check, reported


def facts(end: str, **tags: float) -> dict[str, Any]:
    """One 10-K with a value (in millions) for each tag."""
    start = f"{int(end[:4]) - 1}{end[4:]}"
    row = {"start": start, "end": end, "form": "10-K", "accn": "a-1", "filed": "2026-02-01"}
    return {
        "cik": 1,
        "facts": {
            "us-gaap": {t: {"units": {"USD": [{**row, "val": v * 1e6}]}} for t, v in tags.items()}
        },
    }


CONTRACTS = "RevenueFromContractWithCustomerExcludingAssessedTax"
CONTRACTS_WITH_TAX = "RevenueFromContractWithCustomerIncludingAssessedTax"
RESEARCH_LINE = "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"

# As filed: `Revenues` is the sales of two joint ventures.
GENERAL_MILLS = facts("2022-05-29", **{"Revenues": 2_134.3, CONTRACTS: 18_992.8})
AMEX = facts("2022-12-31", **{"RevenuesNetOfInterestExpense": 52_862, CONTRACTS: 34_219})


@pytest.mark.parametrize(
    ("tags", "report", "total"),
    [
        (REVENUE, GENERAL_MILLS, 18_992.8),
        (REVENUE, AMEX, 52_862),
        # Walmart: total revenue includes membership fees, net sales do not.
        (REVENUE, facts("2024-01-31", **{"Revenues": 648_125, CONTRACTS: 642_637}), 648_125),
        # Made up: hedging losses can put the total just below revenue from customers.
        (REVENUE, facts("2018-12-31", **{"Revenues": 9_990, CONTRACTS: 10_000}), 9_990),
        # Philip Morris: revenue with excise taxes is not its net revenue.
        (REVENUE, facts("2022-12-31", **{CONTRACTS: 31_762, CONTRACTS_WITH_TAX: 80_669}), 31_762),
        (REVENUE, facts("2025-12-27", **{CONTRACTS_WITH_TAX: 24_942}), 24_942),  # Kraft Heinz
        # Johnson & Johnson: a small part under the short name, once even zero.
        (
            RESEARCH,
            facts("2025-12-28", ResearchAndDevelopmentExpense=109, **{RESEARCH_LINE: 14_665}),
            14_665,
        ),
        (
            RESEARCH,
            facts("2023-01-01", ResearchAndDevelopmentExpense=0, **{RESEARCH_LINE: 14_135}),
            14_135,
        ),
    ],
)
def test_the_total_is_chosen(tags: Any, report: dict[str, Any], total: float) -> None:
    [found] = annual(report, tags, "duration")
    assert found.value == pytest.approx(total * 1e6)


def test_every_reader_of_sec_figures_agrees() -> None:
    [point] = annual_values(GENERAL_MILLS, METRICS["revenue"], 2022, 2022)
    assert point.value_usd == 18_992.8e6
    assert select_facts(GENERAL_MILLS, "a-1")[("revenue", 2022)] == 18_992.8e6
    assert reported(GENERAL_MILLS, "total revenue", 2022) == (18_992.8e6,)


@pytest.mark.parametrize(
    ("report", "figure", "ok"),
    [
        (GENERAL_MILLS, "$18,992.8 million", True),
        (GENERAL_MILLS, "$2,134.3 million", False),  # the joint ventures
        (AMEX, "$52,862 million", True),
        (AMEX, "$34,219 million", False),  # fees only
    ],
)
def test_cross_check_rejects_a_part(report: dict[str, Any], figure: str, ok: bool) -> None:
    assert cross_check(f"Total revenue, FY2022: {figure} [Source 1]", report).ok is ok


def test_net_sales_beside_a_larger_total_still_pass() -> None:
    walmart = facts("2024-01-31", **{"Revenues": 648_125, CONTRACTS: 642_637})
    assert cross_check("Net sales, FY2024: $642,637 million [Source 1]", walmart).ok


def test_losses_and_other_periods() -> None:
    loss = facts("2022-12-31", NetIncomeLoss=-540.7)
    [found] = annual(loss, METRICS["net_income"].tags, "duration")
    assert found.value == -540.7e6
    quarter = facts("2022-12-31", Revenues=100)
    quarter["facts"]["us-gaap"]["Revenues"]["units"]["USD"][0]["start"] = "2022-10-01"
    assert annual(quarter, REVENUE, "duration") == []
