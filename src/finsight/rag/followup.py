"""Complete a question that leaves out what the one before it said.

    Adobe net sales 2026   ->  ok adobe 2025     =  Adobe net sales in fiscal 2025
    Adobe net sales 2025   ->  and Microsoft?    =  Microsoft Corp net sales in fiscal 2025
    Adobe net sales 2025   ->  net income?       =  net income for Adobe Inc. in fiscal 2025?

Only the company, the item and the years are carried over, by rules and without the model,
and the page shows the completed question. A question is left as it is when it is complete,
or when it holds a word the rules do not know: that may be the name of another company.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from finsight.rag.retriever import detect_tickers, mention
from finsight.sec.asked import WITHOUT_MEANING, asked_item, asks_nothing
from finsight.sec.formulas import read
from finsight.sec.years import listed, several_years, years_in

_ONE = r"(?:fiscal\s+)?(?:years?\s+)?(?:FY\s?)?(?:(?:19|20)\d{2}|(?<=FY)\d{2}|(?<=FY )\d{2})\b"
_PERIOD = re.compile(
    rf"\s*(?:\b(?:in|for|during|of|from|between|over)\s+)?(?:\bthe\s+)?\b{_ONE}"
    rf"(?:\s*(?:,|&|-|\u2013|\b(?:to|and|through|until)\b)\s*(?:and\s+)?{_ONE})*",
    re.IGNORECASE,
)
_MONTH = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november"
    r"|december)\b|\d-\d",
    re.IGNORECASE,
)
_LEAD = re.compile(
    r"^\s*(?:(?:ok|okay|and|so|now|then|also|but|what about|how about)\b[\s,]*)+", re.IGNORECASE
)
# A period that is not simply one or more fiscal years cannot be exchanged for another year.
_OTHER_PERIOD = re.compile(
    r"\b(?:since|before|after|until|till|compared|than|versus|vs|prior|previous|last|next|ago"
    r"|q[1-4]|quarter(?:s|ly)?)\b",
    re.IGNORECASE,
)
# Words without meaning that are stock tickers when written in capitals: NOW, SO, ALL, IT, ON.
_CAPITALS = re.compile(r"\b[A-Z]+\b")
_NOT_TICKERS = {"FY", "I", "OK", "USD"}
_OWN = re.compile(r"\b(?:its|their|the company's)\b", re.IGNORECASE)


def complete(question: str, previous: str, companies: Mapping[str, str]) -> str | None:
    """The question with what it leaves out taken from `previous`, the last complete one;
    None when there is nothing to add. `companies`: ticker -> name, as it should be shown."""
    known = dict(companies)
    before, named = detect_tickers(previous, known), detect_tickers(question, known)
    if len(before) != 1 or len(named) > 1 or _MONTH.search(previous) or _MONTH.search(question):
        return None
    period, old_period = _period(question), _period(previous)
    if period is None or old_period is None:
        return None  # not clear which years are meant
    ticker = named[0] if named else before[0]
    if any(
        w.lower() in WITHOUT_MEANING or _LEAD.match(w)
        for w in set(_CAPITALS.findall(question)) - {*named, *_NOT_TICKERS}
    ):
        return None  # "NOW net income" is about ServiceNow
    same = ticker == before[0]
    if asks_nothing(question, ticker, known):
        if not period and same:
            return None  # "ok", or the company's name alone
        if _OTHER_PERIOD.search(previous):
            return None
        body = _PERIOD.sub("", previous)
        if not same:
            body = mention(before[0], known[before[0]]).sub(
                lambda m: known[ticker] + ("'s" if re.search(r"'s?$", m[0]) else ""), body
            )
        return _join(body, period or old_period, "?" if previous.rstrip().endswith("?") else "")
    if named and period:
        return None  # complete
    # Only a question that is understood completely says for certain which company and years
    # were meant: "Adobe revenue in Q3 2025" and "Target and Adobe revenue 2025" are not.
    if not (
        asked_item(_PERIOD.sub("", previous), before[0], known)
        or read(previous, before[0], known)
        or asks_nothing(previous, before[0], known)
    ):
        return None
    lead = _LEAD.match(question)
    body = question[lead.end() :] if lead else question
    if not named:
        body, own = _OWN.subn(f"{known[ticker]}'s", body)
        if not own:
            body = f"{body.rstrip(' ?.')} for {known[ticker]}"
            if period:  # "net income 2024" -> "net income for Adobe Inc. in fiscal 2024"
                body = _PERIOD.sub("", body)
    if not period and (same or lead):
        period = old_period
    elif named:
        return None  # another company and no year: a question of its own
    body = _PERIOD.sub("", body)
    done = _join(body, period, "?" if question.rstrip().endswith("?") else "")
    # Certain only when nothing but a known item is left of it.
    return done if asked_item(body, ticker, known) or read(done, ticker, known) else None


def _period(text: str) -> str | None:
    """ " in fiscal 2025", " from 2020 to 2022", "" without a year, None when unclear."""
    years = sorted(years_in(text))
    if len(years) < 2:
        return f" in fiscal {years[0]}" if years else ""
    several = several_years(text)
    if several is None:
        return None
    first, last = several[0][0], several[0][-1]
    if last - first == len(several[0]) - 1:
        return f" from {first} to {last}"
    return f" in {listed(several[0])}"


def _join(body: str, period: str, end: str) -> str:
    body = re.sub(r"\s+", " ", body).strip(" ?,")
    return re.sub(r"(?<!\bInc)(?<!\bCorp)(?<!\bCo)(?<!\bLtd)\.$", "", body) + period + end
