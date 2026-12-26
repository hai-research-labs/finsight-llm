"""Complete a question that leaves out what the one before it said.

    Adobe net sales 2026   ->  ok adobe 2025     =  Adobe net sales in fiscal 2025
    Adobe net sales 2025   ->  and Microsoft?    =  Microsoft Corp net sales in fiscal 2025
    Adobe net sales 2025   ->  net income?       =  net income for Adobe Inc. in fiscal 2025?
    Adobe net income 2025  ->  2020 income?      =  net income for Adobe Inc. in fiscal 2020?

Only the company, the item and the years are carried over, by rules and without the model,
and the page shows the completed question. A question is left as it is when it is complete,
or when it holds a word the rules do not know: that may be the name of another company.
`carried` says which question the next follow-up is completed from.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping

from finsight.rag.normalize import FINANCE_TERMS, ORDINARY_WORDS
from finsight.rag.retriever import detect_tickers, mention
from finsight.sec.asked import WITHOUT_MEANING, asked_item, asks_nothing, words_left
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
# "same for 2020", "what was it in 2020?", "no, i meant 2020" ask for the same item again.
_AGAIN = re.compile(
    r"\b(?:(?:the )?same(?: thing)?|(?:i |we )?(?:meant?|want)|(?:show|give|tell) (?:me|us)"
    r"|what(?:'s| is| was| were) (?:it|that|this)|how much(?: (?:is|was) (?:it|that|this))?"
    r"|no|sorry|pls|plz|please|again|instead)\b",
    re.IGNORECASE,
)
# "the year before" is a year only when the question before is about one year.
_NEXT_TO = re.compile(
    r"\b(?:the |a )?(?:(?P<before>(?:year (?:before|earlier|prior)|(?:previous|prior|preceding)"
    r" year))|(?:year (?:after|later)|(?:next|following) year))(?: (?:that|it))?(?=\W*$)",
    re.IGNORECASE,
)
# A year after one of these words is what another year is compared with: "growth from 2024".
_BASIS = re.compile(
    r"\b(?P<word>from|over|on|than|since|versus|vs\.?|compared (?:to|with)|relative to)"
    r" (?:fiscal |FY ?)?(?P<year>(?:19|20)\d{2})(?=\W*$)",
    re.IGNORECASE,
)
_GROWTH = re.compile(r"\bgr(?:ow|ew|own|owth)\b", re.IGNORECASE)
_CHANGE = re.compile(r"\b(?:gr(?:ow|ew|own|owth)|cagr|change)\b", re.IGNORECASE)
_DID_IT_GROW = re.compile(
    r"\b(?:how (?:much|fast) )?(?:did|has) (?:it|they|that) gr(?:ow|own)\b", re.I
)
# A short name for an item -> its full name, by the item of the question before ("" for any
# other). "margin" alone stays open, and the page then asks which margin is meant.
_PROFIT = {"gross": "gross profit", "operating": "operating income", "": "net income"}
_SHORT = {
    **dict.fromkeys(("income", "profit", "profits", "earnings"), _PROFIT),
    "margin": {"gross": "gross margin", "operating": "operating margin", "net": "net margin"},
    "growth": {"net": "net income growth", "operating": "operating income growth"}
    | {"gross": "gross profit growth", "": "revenue growth"},
    "cash flow": {"free": "free cash flow", "": "operating cash flow"},
}
# Not in FINANCE_TERMS, where they are too short for the spelling rule.
_ABBREVIATED = {"eps", "tax", "sg&a", "r&d", "fcf", "capex", "cogs"}
# Finance terms that name no item by themselves, words that may stand beside an item, and
# ordinary words that also begin or end the name of a company ("Growth Capital").
_NO_ITEM_TEXT = "gross operating current total fiscal annual percent percentage basic statement"
_ITEMS = (FINANCE_TERMS - set(_NO_ITEM_TEXT.split())) | _ABBREVIATED
_IN_NAMES = {"capital", "liquidity", "key"}
_BESIDE_ITEMS = (FINANCE_TERMS - _IN_NAMES) | (
    _ABBREVIATED | {"net", "main", "major", "biggest", "largest", "per"}
)
# Words that a remark on the last answer may use, besides the ordinary ones.
_REMARK_TEXT = """
    why how fall fell drop dropped rise rose grow grew happen happened should buy sell think
    good bad ok okay sure right wrong correct no yes sorry pls great cool nice or not so
    net before after earlier
"""
_REMARK = (ORDINARY_WORDS - _IN_NAMES) | WITHOUT_MEANING | _ABBREVIATED | set(_REMARK_TEXT.split())
_OWN = re.compile(r"\b(?:its|their|the company's)\b", re.IGNORECASE)


def complete(question: str, previous: str, companies: Mapping[str, str]) -> str | None:
    """The question with what it leaves out taken from `previous`, the last complete one;
    None when there is nothing to add. `companies`: ticker -> name, as it should be shown."""
    known = dict(companies)
    before, named = detect_tickers(previous, known), detect_tickers(question, known)
    if len(before) != 1 or len(named) > 1 or _MONTH.search(previous) or _MONTH.search(question):
        return None
    ticker = named[0] if named else before[0]
    old_years = years_in(previous)
    changed = _CHANGE.search(previous) is not None
    # "Growth from 2024 to 2025" is the growth of 2025.
    one_year = len(old_years) == 1 or (
        changed and len(old_years) == 2 and max(old_years) - min(old_years) == 1
    )
    question = _DID_IT_GROW.sub("growth", question)
    if one_year and not years_in(question):
        old = max(old_years)
        question = _NEXT_TO.sub(lambda m: str(old - 1 if m["before"] else old + 1), question)
    basis = _BASIS.search(question)
    if basis and len(years_in(question)) == 1:
        start, end = int(basis["year"]), max(old_years, default=0)
        # After growth in 2025, or figures up to 2025, "from 2020?" gives another first year.
        moved = (changed or len(old_years) > 1) and asks_nothing(
            _AGAIN.sub(" ", _BASIS.sub(" ", question)), ticker, known
        )
        if moved or _GROWTH.search(question):
            if start >= end or not (moved or one_year):
                return None
            question = f"{question[: basis.start()]}from {start} to {end}{question[basis.end() :]}"
        elif basis["word"].lower() != "from":
            return None  # "net income over 2024" asks for a change, not for one year
    period, old_period = period_of(question), period_of(previous)
    if period is None or old_period is None:
        return None  # not clear which years are meant
    if _may_name_ticker(question, named):
        return None  # "NOW net income" is about ServiceNow
    same = ticker == before[0]
    if asks_nothing(_AGAIN.sub(" ", question), ticker, known):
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
    old_item = asked_item(_PERIOD.sub("", previous), before[0], known)
    if not (
        old_item
        or read(previous, before[0], known)
        or asks_nothing(previous, before[0], known)
        or (_finance_only(previous, before[0], known) and not _OTHER_PERIOD.search(previous))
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
    left = words_left(body, ticker, known)
    names = _SHORT.get(" ".join(left), {})
    kind = old_item.label.lower().split()[0] if old_item else ""
    full = names.get(kind) or names.get("")
    if full:
        body = re.sub(rf"\b{' '.join(left)}\b", full, body, count=1, flags=re.IGNORECASE)
    done = _join(body, period, "?" if question.rstrip().endswith("?") else "")
    # Certain when nothing but a known item is left of it. With words that cannot be the name
    # of a company, the report is asked ("debt 2020"), or the page asks back ("margin").
    if asked_item(body, ticker, known) or read(done, ticker, known) or left == ["margin"]:
        return done
    plain = not named and _finance_only(body, ticker, known)
    return done if plain and not _OTHER_PERIOD.search(question) else None


def _finance_only(text: str, ticker: str, companies: Mapping[str, str]) -> bool:
    """True when finance terms are all that is left beside the company, and one is an item."""
    left = set(words_left(_PERIOD.sub("", text), ticker, companies))
    return left <= _BESIDE_ITEMS and not _ITEMS.isdisjoint(left)


def carried(question: str, previous: str | None, companies: Mapping[str, str]) -> str:
    """The question that the next follow-up is completed from: this one, or still the one
    before it when this one is a remark that names no company ("why did it fall?"). A word
    that may be the name of another company ("Tesla revenue 2025") ends what was before."""
    if not previous or detect_tickers(question, dict(companies)) or _may_name_ticker(question):
        return question
    words = words_left(question, "", companies)
    return previous if set(words) <= _REMARK else question


def _may_name_ticker(question: str, named: Collection[str] = ()) -> bool:
    """True for a word such as NOW or ALL in capitals that is not a company named here."""
    capitals = set(_CAPITALS.findall(question)) - {*named, *_NOT_TICKERS}
    return any(w.lower() in WITHOUT_MEANING or _LEAD.match(w) for w in capitals)


def period_of(text: str) -> str | None:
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
