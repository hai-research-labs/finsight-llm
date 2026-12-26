"""Recognize a question that puts two companies side by side.

The app answers about one company at a time. "Compare Microsoft and Apple revenue in 2025"
went to the model, which had passages of both reports and declined after half a minute.
`one_at_a_time` finds such a question by rules and gives the same question for each company.

A question that only mentions a second company is left alone: "How does Adobe describe the
competition with Microsoft?" is about Adobe.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from finsight.rag.followup import period_of
from finsight.rag.retriever import detect_tickers, mention
from finsight.sec.asked import asked_item, words_left
from finsight.sec.formulas import growth_choices, read

_NAME = "\x00"
# "Microsoft and Apple", "Microsoft vs. Apple's", "Microsoft, Nike and Apple"
_SIDE_BY_SIDE = re.compile(
    rf"{_NAME}\s*(?:,|&|/|\b(?:and|or|vs\.?|versus|against|with|to|than)\b)"
    rf"\s*(?:(?:and|or)\s+)?{_NAME}",
    re.IGNORECASE,
)
# "Adobe's revenue from Apple and Microsoft" is about Adobe.
_ABOUT_ANOTHER = re.compile(rf"{_NAME}.*\b(?:from|by|through|on)\s+{_NAME}", re.IGNORECASE)
_COMPARES = re.compile(r"\b(?:compar\w+|versus|vs|than|which|who|difference)\b", re.IGNORECASE)
_ASKS_TO_COMPARE = re.compile(
    r"^\W*(?:(?:please|can you|could you)\s+)*(?:compare|comparison of)\b", re.IGNORECASE
)
_COMPARING_TEXT = """
    compare compared comparing comparison versus vs against between both or with than which who
    difference higher lower more less bigger larger greater smaller better worse respectively each
    side
"""
_COMPARING = frozenset(_COMPARING_TEXT.split())


def one_at_a_time(question: str, companies: Mapping[str, str], limit: int = 4) -> list[str] | None:
    """The question for each company it compares; None when it does not compare companies.
    The list is empty when the comparison is not about a known item. `companies`: ticker ->
    name, as it should be shown."""
    known = dict(companies)
    tickers = detect_tickers(question, known)
    if len(tickers) < 2:
        return None
    text = question
    for ticker in tickers:
        text = mention(ticker, known[ticker]).sub(_NAME, text)
    side_by_side = _SIDE_BY_SIDE.search(text) is not None
    if text.count(_NAME) < 2 or _ABOUT_ANOTHER.search(text):
        return None
    if not side_by_side and not _COMPARES.search(text):
        return None
    item = [w for w in words_left(text.replace(_NAME, " "), "", known) if w not in _COMPARING]
    period = period_of(text)
    # In the order of the question.
    tickers.sort(key=lambda t: _start(question, t, known))
    each = [f"What was {known[t]}'s {' '.join(item)}{period or ''}?" for t in tickers[:limit]]
    if item and period is not None and _understood(each[0], item, tickers[0], known):
        return each
    nothing_else = side_by_side and not item  # "MSFT vs AAPL"
    return [] if nothing_else or _ASKS_TO_COMPARE.search(question) else None


def _start(question: str, ticker: str, companies: Mapping[str, str]) -> int:
    found = mention(ticker, companies[ticker]).search(question)
    return found.start() if found else len(question)


def _understood(question: str, item: list[str], ticker: str, companies: Mapping[str, str]) -> bool:
    return (
        item == ["margin"]  # the page then asks which one
        or asked_item(" ".join(item), ticker, companies) is not None
        or read(question, ticker, companies) is not None
        or bool(growth_choices(question, ticker, companies))
    )
