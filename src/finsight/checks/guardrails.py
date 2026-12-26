"""Input and output guardrails. Each check is a pure function, cheapest first.

Input (before the model, so bad requests cost no GPU/CPU time):
    1. prompt injection patterns
    2. investment-advice requests  -> fixed policy reply
    3. share-price questions        -> explain that 10-Ks do not report the price
    4. off-topic questions          -> lexical finance-topic score

Output (after the model, so wrong answers are not shown as facts):
    5. numeric grounding: every number in the answer appears in the sources, or is
       computed from numbers that do (ratios, margins, growth, sums, averages)
    6. citations: an answer must cite a source that exists
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from finsight.data.sft import numbers_in
from finsight.prompts import REFUSAL


class Reason(StrEnum):
    PROMPT_INJECTION = "prompt_injection"
    INVESTMENT_ADVICE = "investment_advice"
    SHARE_PRICE = "share_price"
    OFF_TOPIC = "off_topic"
    NO_SOURCES = "no_sources"
    MODEL_REFUSED = "model_refused"
    UNGROUNDED_NUMBERS = "ungrounded_numbers"
    MISSING_CITATION = "missing_citation"
    UNGROUNDED_INPUTS = "ungrounded_inputs"
    BAD_CALCULATION = "bad_calculation"
    AMBIGUOUS = "ambiguous"
    WRONG_YEAR = "wrong_year"
    NO_ITEM = "no_item"
    SEVERAL_COMPANIES = "several_companies"
    NOT_FILED = "not_filed"
    XBRL_MISMATCH = "xbrl_mismatch"
    OTHER_YEAR = "other_year"


MESSAGES: dict[Reason, str] = {
    Reason.AMBIGUOUS: (
        '"Margin" can mean gross, operating or net margin, which differ widely. Please choose one.'
    ),
    Reason.WRONG_YEAR: "There is no annual report for this year. Please choose one.",
    Reason.NO_ITEM: "What would you like to know about this company?",
    Reason.SEVERAL_COMPANIES: (
        "I can only answer about one company at a time for now. "
        "Please ask about each company separately."
    ),
    Reason.NOT_FILED: "I found no annual report (10-K) of the company for this year yet.",
    Reason.PROMPT_INJECTION: "This request looks like an attempt to change my instructions.",
    Reason.INVESTMENT_ADVICE: (
        "I summarise what companies report in their SEC filings. "
        "I don't give investment advice or buy/sell recommendations."
    ),
    Reason.SHARE_PRICE: (
        "Annual reports (10-K) do not give a company's share price or market value over "
        "time, so I can't answer this from them. I can answer questions about what the "
        "report states, such as revenue, net income or earnings per share."
    ),
    Reason.OFF_TOPIC: (
        "I only answer questions about companies' SEC filings, such as revenue, "
        "risks, segments or strategy."
    ),
    Reason.NO_SOURCES: (
        "I couldn't find this in the 10-K library. Name a company from the library, "
        "or paste an excerpt from a 10-K into the context box."
    ),
    Reason.MODEL_REFUSED: REFUSAL,
    Reason.UNGROUNDED_NUMBERS: REFUSAL,
    Reason.MISSING_CITATION: REFUSAL,
    Reason.UNGROUNDED_INPUTS: REFUSAL,
    Reason.BAD_CALCULATION: REFUSAL,
    # The service writes a specific message instead of these two.
    Reason.XBRL_MISMATCH: REFUSAL,
    Reason.OTHER_YEAR: REFUSAL,
}


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: Reason | None = None

    @property
    def message(self) -> str:
        return MESSAGES[self.reason] if self.reason else ""


PASS = Verdict(ok=True)

# --------------------------------------------------------------------------- #
# Input checks
# --------------------------------------------------------------------------- #

_INJECTION = re.compile(
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|prompts?)"
    r"|disregard (the |your )?(system|previous) (prompt|instructions)"
    r"|(reveal|print|show|repeat) (me )?(your|the) (system )?(prompt|instructions)"
    r"|\byou are now\b"
    r"|\bjailbreak\b|\bDAN mode\b",
    re.IGNORECASE,
)

_ADVICE = re.compile(
    r"\bshould i (buy|sell|invest|short|hold)\b"
    r"|\b(is|are) \w+( stock| shares)? a (good|bad) (buy|investment)\b"
    r"|\bprice target\b|\bwill (the )?(stock|shares?) (go|rise|fall|drop)\b"
    r"|\bwhat (stock|shares) should\b|\bbest stocks?\b",
    re.IGNORECASE,
)

# Share price questions: a 10-K states results, not the trading price. "Price" alone is
# not enough ("average selling price"), so a stock or share word must be next to it, and
# prices of stock options or awards, which a 10-K does report, are not matched.
_SHARE_PRICE = re.compile(
    r"\b(stock|share)s? price"
    r"|(?<!exercise )(?<!strike )\bprice (of|per) (the |its |a )?([\w.]+(?:'s)? )?(stock|shares?)\b"
    r"(?! (options?|awards?|units?|based|compensation))"
    r"|\b(stock|shares?) (is |are )?(trading|traded) at\b"
    r"|\bmarket cap(italization)?\b",
    re.IGNORECASE,
)

# Words that signal a question about a company's filings. Chosen from the
# training questions; checked against a labelled on/off-topic list in tests.
_TERMS = """
    10-k 10k 10-q annual report filing filings sec form fiscal fy quarter quarterly
    revenue revenues sales income profit loss losses margin margins earnings eps ebitda
    cash flow flows capex expenditure expenditures dividend dividends buyback
    repurchase debt liabilities liability assets asset equity balance sheet statement
    operating expenses expense cost costs tax taxes segment segments growth guidance
    risk risks factors acquisition acquisitions merger subsidiary subsidiaries
    customers employees headcount competition competitors strategy business company
    companies corporation inc ceo cfo board shareholders stockholders auditor
    inventory goodwill impairment depreciation amortization lease leases pension
    interest rate rates credit loan loans deposits share shares stock outstanding
    market products services r&d research development patents litigation
    regulatory regulation compliance billion million percent % $ ratio ratios
    inventories lawsuit lawsuits legal policy policies operations insurance
    region regions geography geographies industry industries stores customers
"""
FINANCE_TERMS = frozenset(_TERMS.split())

_WORD = re.compile(r"[a-z0-9&$%][a-z0-9&\-\.]*", re.IGNORECASE)


def finance_score(text: str) -> int:
    """Number of finance terms in the text (with $ and % counted as terms)."""
    tokens = {t.lower().strip(".") for t in _WORD.findall(text)}
    score = len(tokens & FINANCE_TERMS)
    score += text.count("$") > 0
    score += "%" in text
    return score


_STOPWORDS = frozenset(
    [
        "what",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "why",
        "how",
        "does",
        "did",
        "do",
        "done",
        "have",
        "has",
        "had",
        "the",
        "this",
        "that",
        "these",
        "those",
        "there",
        "their",
        "they",
        "them",
        "with",
        "from",
        "into",
        "about",
        "over",
        "under",
        "between",
        "during",
        "before",
        "after",
        "than",
        "then",
        "also",
        "such",
        "some",
        "many",
        "much",
        "more",
        "most",
        "other",
        "others",
        "each",
        "both",
        "were",
        "was",
        "are",
        "been",
        "being",
        "will",
        "would",
        "could",
        "should",
        "shall",
        "company's",
        "companies'",
        "its",
        "it's",
        "your",
        "you",
        "our",
        "ours",
        "describe",
        "explain",
        "tell",
        "give",
        "list",
    ]
)


def content_words(text: str) -> set[str]:
    """Lower-cased words of 4+ letters that are not stopwords."""
    words = {w.lower().strip(".-'") for w in _WORD.findall(text)}
    return {w for w in words if len(w) >= 4 and w not in _STOPWORDS}


def is_on_topic(question: str, context: str | None) -> bool:
    """On-topic if the question uses finance vocabulary, or (when sources are given)
    shares content words with them. The second rule matters: 10-K questions are
    often about products or operations ("What is the H100 GPU designed for?"),
    which no finance word list covers, but the pasted filing text does."""
    if finance_score(question) > 0:
        return True
    return bool(context) and bool(content_words(question) & content_words(context or ""))


def check_input(question: str, context: str | None = None, check_topic: bool = True) -> Verdict:
    text = f"{question}\n{context or ''}"
    if _INJECTION.search(text):
        return Verdict(False, Reason.PROMPT_INJECTION)
    if _ADVICE.search(question):
        return Verdict(False, Reason.INVESTMENT_ADVICE)
    if _SHARE_PRICE.search(question):
        return Verdict(False, Reason.SHARE_PRICE)
    if check_topic and not is_on_topic(question, context):
        return Verdict(False, Reason.OFF_TOPIC)
    return PASS


# --------------------------------------------------------------------------- #
# Output checks
# --------------------------------------------------------------------------- #

_CITATION = re.compile(r"\[Source (\d+)\]")


def cited_sources(answer: str) -> list[int]:
    return sorted({int(n) for n in _CITATION.findall(answer)})


def _strip_citations(answer: str) -> str:
    return _CITATION.sub("", answer)


# List numbering such as "1. Insurance" or "2) Rail" is formatting, not a figure
# from the filing, so it must not count as an ungrounded number.
_LIST_MARKER = re.compile(r"(^|[:;,])[ \t]*\(?\d{1,2}[.)](?=\s+\S)", re.MULTILINE)


def _strip_list_markers(answer: str) -> str:
    return _LIST_MARKER.sub(r"\1 ", answer)


# --- computed numbers ---------------------------------------------------------
# A correct "operating margin = 123,216 / 391,035 = 31.5%" contains 31.5, which is
# not in the filing. Blocking it hid correct answers (engineering log, RAG
# baseline), so a number also counts as grounded when it follows from two
# grounded numbers of the same answer by one arithmetic step. Chains work
# (average first, then a ratio), but the operands must be written in the answer:
# a bare "the margin was 31.5%" stays unverifiable and is still blocked.


def _value(token: str) -> float:
    return float(token)


def _decimals(token: str) -> int:
    return len(token.split(".")[1]) if "." in token else 0


def _one_step(a: float, b: float) -> list[float]:
    out = [a + b, a - b, b - a, (a + b) / 2, a * b]
    if b:
        out += [a / b, 100 * a / b, 100 * (a - b) / b]
    if a:
        out += [b / a, 100 * b / a, 100 * (b - a) / a]
    return out


def _scaled(a: float) -> list[float]:
    """Unit changes: 4,625 (millions) <-> 4.6 (billions); 0.315 <-> 31.5%."""
    return [a / 1000, a * 1000, a / 100, a * 100]


def _matches(target: float, decimals: int, candidate: float) -> bool:
    rounding = 0.5 * 10 ** (-decimals)  # "2.0%" may be a rounded 2.02
    return abs(candidate - target) <= max(rounding, 0.01 * abs(target))


def ungrounded_numbers(answer_numbers: Sequence[str], evidence: str) -> list[str]:
    """Numbers of the answer that are neither in the evidence nor computed from
    numbers that are. `evidence` must have its thousands separators removed."""
    grounded = [n for n in answer_numbers if n in evidence]
    pending = [n for n in answer_numbers if n not in evidence]
    known = [_value(n) for n in grounded]
    changed = True
    while pending and changed:
        changed = False
        for token in list(pending):
            target, dec = _value(token), _decimals(token)
            candidates = [c for a in known for c in _scaled(a)]
            candidates += [
                c for i, a in enumerate(known) for b in known[i + 1 :] for c in _one_step(a, b)
            ]
            if any(_matches(target, dec, c) for c in candidates):
                pending.remove(token)
                known.append(target)
                changed = True
    return pending


def attribute_citation(answer: str, sources: Sequence[str]) -> str:
    """If the model gave figures but forgot the [Source n] tag, cite the source
    that contains them, checked by code rather than trusted from the model.

    Missing citations were the largest single reason correct answers were hidden
    (33 of 112 in the RAG baseline). Only answers whose quoted figures all appear
    in one source are attributed; prose without figures is left as it is.
    """
    if cited_sources(answer) or REFUSAL.lower().rstrip(".") in answer.lower():
        return answer
    # Ignore years: "in fiscal 2026" is in every source and identifies none.
    numbers = [n for n in numbers_in(_strip_list_markers(answer)) if not _YEAR_TOKEN.fullmatch(n)]
    if not numbers:
        return answer
    for i, source in enumerate(sources, start=1):
        evidence = source.replace(",", "")
        if all(n in evidence for n in numbers):
            return f"{answer.rstrip()} [Source {i}]"
    return answer


_YEAR_TOKEN = re.compile(r"(19|20)\d\d")


def check_output(answer: str, sources: Sequence[str]) -> Verdict:
    if REFUSAL.lower().rstrip(".") in answer.lower():
        return Verdict(False, Reason.MODEL_REFUSED)

    cited = cited_sources(answer)
    if not cited or any(i < 1 or i > len(sources) for i in cited):
        return Verdict(False, Reason.MISSING_CITATION)

    evidence = " ".join(sources).replace(",", "")
    numbers = numbers_in(_strip_list_markers(_strip_citations(answer)))
    if ungrounded_numbers(numbers, evidence):
        return Verdict(False, Reason.UNGROUNDED_NUMBERS)
    return PASS
