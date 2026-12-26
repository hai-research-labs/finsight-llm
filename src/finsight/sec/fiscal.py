"""Which fiscal year a reporting period belongs to.

The app uses the company's own name for a year. For nearly all companies this is the
calendar year it ends in (Walmart's fiscal 2026 ends in January 2026). Two groups
differ. Some retailers name a year that ends around the end of January after the year
it began in: Ulta Beauty's fiscal 2025 ended on January 31, 2026. No date shows this, but
each 10-K files the name of its year, which `named_after_start` reads. The other group are those
that close on a weekday near December 31 ("52/53-week" years). In some years
that day falls in the first days of January, but the year is still the one that
just ended: Johnson & Johnson's fiscal 2022 ended on January 1, 2023, and its
fiscal 2023 on December 31, 2023. Without the exception both are "2023".

Every place that turns a period end into a year uses `fiscal_year_of`, so
filings, search labels, SEC figures and checks agree. Where the name can be taken for
another year, `year_end_note` tells the reader when the year ended.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

# A year that closes on the weekday nearest December 31 ends on January 3 at the
# latest; a week leaves room for other conventions. Retailers' years end in the
# last days of January, far from this limit.
_LAST_SPILLOVER_DAY = 7
# The name that a 10-K files is sometimes wrong (Best Buy's for the year to January 2021), and
# a company can change its habit, so most of the latest reports decide.
_REPORTS_ASKED = 5


def fiscal_year_of(period_end: str, after_start: bool = False) -> int:
    """Fiscal year of a period that ends on `period_end` ("2023-01-01" -> 2022).
    `after_start`: the company names a year ending early in the calendar year after the
    year before (`named_after_start`)."""
    end = date.fromisoformat(period_end)
    if end.month == 1 and end.day <= _LAST_SPILLOVER_DAY:
        return end.year - 1
    return end.year - 1 if after_start and two_names(period_end) else end.year


def two_names(period_end: str) -> bool:
    """True when companies name a year ending on this day in two ways: from January 8 to the
    first days of March."""
    end = date.fromisoformat(period_end)
    return (1, _LAST_SPILLOVER_DAY) < (end.month, end.day) <= (3, 7)


def named_after_start(us_gaap: Mapping[str, Any]) -> bool:
    """Whether the company names such a year after the year before, by the names filed with
    its latest 10-Ks (`fy` in the SEC's company facts)."""
    reports: dict[str, tuple[str, str, int]] = {}  # accession -> filed, period end, name
    for tag in ("NetIncomeLoss", "NetCashProvidedByUsedInOperatingActivities"):
        for r in us_gaap.get(tag, {}).get("units", {}).get("USD", []):
            if r.get("form") != "10-K" or not r.get("end") or not r.get("fy"):
                continue
            report = str(r.get("filed", "")), str(r["end"]), int(r["fy"])
            # A report also holds the years before its own.
            key = str(r.get("accn", ""))
            reports[key] = max(reports.get(key, report), report)
    latest = [(end, name) for _, end, name in sorted(reports.values()) if two_names(end)]
    latest = latest[-_REPORTS_ASKED:]
    return 2 * sum(name == int(end[:4]) - 1 for end, name in latest) > len(latest)


def year_end_note(period_end: str | None) -> str:
    """ " (ended January 31, 2026)" for a year whose name can be taken for another year."""
    if not period_end or not two_names(period_end):
        return ""
    end = date.fromisoformat(period_end)
    return f" (ended {end:%B} {end.day}, {end.year})"
