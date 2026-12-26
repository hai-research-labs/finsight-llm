"""The years a question asks for, and the years an answer is about.

"2018 to 2020" asks for three years, "2018 and 2020" for two. A figure of another year than
asked is wrong for the user, however well it is sourced.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import datetime

from finsight.sec.fiscal import fiscal_year_of

MAX_YEARS = 25

YEAR = re.compile(r"\b(?:FY\s?)?((?:19|20)\d{2})\b|\bFY\s?(\d{2})\b", re.IGNORECASE)
_ONE = r"(?:fiscal\s+(?:years?\s+)?|FY\s*)?(?<!\d)((?:19|20)\d{2})(?!\d)"
_RANGE = re.compile(
    rf"\bbetween\s+{_ONE}\s+and\s+{_ONE}"
    rf"|\b{_ONE}\s*(?:to|through|until|till|-|\u2013)\s*{_ONE}",
    re.IGNORECASE,
)
# "2018, 2020 and 2022", with common misspellings of "and". Other words between two years
# ("2022 not 2021", "2022 excluding 2021") mean something else.
_AND = r"(?:and|ans|adn|nad|amd|abd|nd|an|or|vs\.?|versus|with|also|plus)"
_LIST = re.compile(rf"\b{_ONE}(?:\s*(?:[,&/]\s*)?(?:{_AND}\s+)?(?:in\s+)?{_ONE})+", re.IGNORECASE)
_NOT_THIS_YEAR = re.compile(
    r"\b(?:not|except|excluding|without|but)(?:\s+[a-z]+){0,3}\s+(?:19|20)\d{2}\b", re.IGNORECASE
)
# "FY18" and the second year of "2018-22". Not "2022-12-31", and not "2018-12" (a month).
_SHORT = re.compile(r"\bFY\s?(\d{2})\b", re.IGNORECASE)
_SHORT_END = re.compile(r"\b(20)(\d{2})(\s*[-\u2013/]\s*)(\d{2})\b(?![-/\u2013\d.,]*\d|-?K\b)")


def years_in(text: str) -> set[int]:
    return {int(full) if full else 2000 + int(short) for full, short in YEAR.findall(text)}


def listed(years: Sequence[int]) -> str:
    """ "2018, 2020 and 2022"."""
    return " and ".join(filter(None, [", ".join(map(str, years[:-1])), str(years[-1])]))


def in_full(question: str) -> str:
    """ "FY18" and "2018-22" with years of four digits."""

    def end(m: re.Match[str]) -> str:
        return f"{m[1]}{m[2]}{m[3]}{m[1]}{m[4]}" if int(m[4]) > int(m[2]) else m[0]

    return _SHORT_END.sub(end, _SHORT.sub(r"20\1", question))


def several_years(question: str) -> tuple[tuple[int, ...], str] | None:
    """The years of a question about more than one year, in order, and the question without
    them. None for one year, or when it is not certain which years are meant."""
    question = in_full(question)
    years: set[int] = set()
    rest = question
    for m in _RANGE.finditer(question):
        start, end = sorted(int(y) for y in m.groups() if y)
        years.update(range(start, end + 1))
    if years:
        rest = _RANGE.sub(" ", question)
        years |= years_in(rest)  # "2018 to 2020 and 2022"
    elif found := _LIST.search(question):
        rest = question[: found.start()] + " " + question[found.end() :]
        years = years_in(found[0])
        if years_in(rest):
            return None
    if not 2 <= len(years) <= MAX_YEARS or _NOT_THIS_YEAR.search(question):
        return None
    return tuple(sorted(years)), YEAR.sub(" ", rest)


# "Total revenue, FY2021: $9,680 million": the years a line of an answer is about. The inputs
# of a calculation start with a name, as in "A = Total revenue, FY2021: $9,680 million".
_ANSWER_LINE = re.compile(
    r"^\s*(?:[A-Za-z]\w*\s*=\s*)?([^\n:=]*)[:=]\s*"
    r"(?:about |approximately |around )?(?:US)?[-($]*\d",
    re.MULTILINE | re.IGNORECASE,
)
# "Notes due 2030": the year is part of the item's name. Not "accounts payable 2021".
_IN_A_NAME = re.compile(
    r"\b(?:due|matur\w+|expir\w+|(?<!accounts )(?<!dividends )payable (?:in|through)|through|until)"
    r"(?:\s+[a-z]+){0,3}\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_CALCULATION = re.compile(r"^(?:Calculation|Formula|Answer):", re.MULTILINE)
# A calculation over every year of a range. "Total revenue" alone is an item's name, so
# "total" counts only when the answer adds figures up.
_OVER_ALL = re.compile(
    r"\b(?:average|avg|mean|sum|combined|cumulative|altogether)\b", re.IGNORECASE
)
_ADDS_UP = re.compile(r"^Formula:[^-/\n]*\+[^-/\n]*$", re.MULTILINE)
# "According to the 2022 10-K" names a report, not the year asked for.
_REPORT = re.compile(
    r"\b(?:19|20)\d{2}\s+(?:10-?K|(?:annual\s+)?(?:report|filing))\b", re.IGNORECASE
)
_DATE = re.compile(
    r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2}),?\s+(\d{4})\b",
    re.IGNORECASE,
)
# "the year before 2022" asks for a year it does not name.
_UNNAMED_YEAR = re.compile(
    r"\b(?:before|after|prior|previous|following|next|since)\b", re.IGNORECASE
)


# A change needs the years it names, not those between them.
_CHANGE = re.compile(
    r"\b(?:chang|grow|grew|increas|decreas|declin|ris(?:e|es|en|ing)\b|rose|fall|fell|drop"
    r"|differ|compar)",
    re.IGNORECASE,
)
# The highest value or the year of something is known only when every year was seen.
_ONE_OF = re.compile(
    r"\b(?:highest|lowest|largest|smallest|biggest|best(?! buy)|worst|most(?! recent)"
    r"|(?<!at )least|peak(?:ed)?|max(?:imum)?|min(?:imum)?|(?:which|what)(?: fiscal)? years?)\b",
    re.IGNORECASE,
)


def _fiscal(date: re.Match[str]) -> str:
    """ "January 1, 2023" -> "2022": the fiscal year that ended on that day. Both names where
    companies differ: "January 31, 2026" -> "2025 2026"."""
    try:
        end = datetime.strptime(f"{date[1].title()} {date[2]} {date[3]}", "%b %d %Y")
    except ValueError:
        return date[0]
    day = end.date().isoformat()
    return " ".join(map(str, sorted({fiscal_year_of(day, True), fiscal_year_of(day)})))


def _given(answer: str) -> set[int]:
    """The years of the figures in an answer."""
    labels = (_IN_A_NAME.sub("", label) for label in _ANSWER_LINE.findall(answer))
    return {y for label in labels for y in years_in(_DATE.sub(_fiscal, label))}


def years_left_out(question: str, answer: str) -> list[int]:
    """The years asked for that an answer with figures for the others does not mention."""
    question = _REPORT.sub(" ", question)
    several, given = several_years(question), _given(answer)
    if several is None or not given:
        return []
    asked = years_in(in_full(question)) if _CHANGE.search(question) else set(several[0])
    return sorted(asked - given - years_in(answer))


def other_years(question: str, answer: str) -> tuple[list[int], list[int]] | None:
    """(years asked for but not given, years given), when the answer has figures of another
    year in place of one that was asked for. A further year next to all those asked, as in a
    comparison, is fine. So is a part of the years asked, unless the answer calculates with
    it or picks one of them: a three-year average of two years is wrong, and so may be the
    best of three years when five were asked for. (A change from 2018 to 2022 needs only
    the years it names.) A safety net for common wordings, not a proof."""
    if years_in(without_report := _REPORT.sub(" ", question)):
        question = without_report
    calculated = _CALCULATION.search(answer) is not None
    asked = years_in(in_full(question))
    one_of = _ONE_OF.search(question) is not None and several_years(question) is not None
    over_all = one_of or not calculated or _OVER_ALL.search(question) or _ADDS_UP.search(answer)
    if over_all and (several := several_years(question)):
        asked = set(several[0])
    given = _given(answer)
    if not given or asked <= given or _UNNAMED_YEAR.search(question):
        return None
    if given <= asked and not calculated and not one_of:
        return None
    return sorted(asked - given), sorted(given)
