"""Which fiscal year a reporting period belongs to.

The app labels a fiscal year by the calendar year it ends in (Walmart's fiscal
2026 ends in January 2026). One group of companies needs an exception: those
that close on a weekday near December 31 ("52/53-week" years). In some years
that day falls in the first days of January, but the year is still the one that
just ended: Johnson & Johnson's fiscal 2022 ended on January 1, 2023, and its
fiscal 2023 on December 31, 2023. Without the exception both are "2023".

Every place that turns a period end into a year uses `fiscal_year_of`, so
filings, search labels, SEC figures and checks agree.
"""

from __future__ import annotations

from datetime import date

# A year that closes on the weekday nearest December 31 ends on January 3 at the
# latest; a week leaves room for other conventions. Retailers' years end in the
# last days of January, far from this limit.
_LAST_SPILLOVER_DAY = 7


def fiscal_year_of(period_end: str) -> int:
    """Fiscal year of a period that ends on `period_end` ("2023-01-01" -> 2022)."""
    end = date.fromisoformat(period_end)
    if end.month == 1 and end.day <= _LAST_SPILLOVER_DAY:
        return end.year - 1
    return end.year
