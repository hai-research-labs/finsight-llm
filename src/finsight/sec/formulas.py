"""Which formula a question asks for ("DPO in 2020", "average margin 2018 to 2020").

"What is Nike's inventory turnover ratio in 2021?" needs three figures and a formula. A small
model can take a figure from the wrong row or year, and the search can miss one of them. The
companies file these figures as data, so the only thing to find out is which formula is meant:

1. `read` (here) turns the question into a formula over filed items. A definition in the
   question ("DPO is defined as: 365 * average accounts payable / ...") is used as it is
   written; without one, the usual formula of the ratio in `NAMED`.
2. finsight.sec.ratios takes the figures from the company's SEC data and computes the result.

The reading is strict, as in finsight.sec.asked: every word must be an item, an operator or a
word without meaning here. Otherwise there is no formula, and the model reads the report.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from functools import partial
from typing import Any, Literal

from finsight.checks.calculator import CalculationError, evaluate
from finsight.rag.retriever import name_variants, short_name, without_names
from finsight.sec.asked import FRAMING, WITHOUT_MEANING, asked_item
from finsight.sec.facts import COMPUTED
from finsight.sec.fiscal import fiscal_year_of
from finsight.sec.years import YEAR, in_full, listed, several_years, years_in

# ---- formulas ---------------------------------------------------------------------------
# A formula is a string with operands such as "<net_income@2022>".

OPERAND = re.compile(r"<(\w+)@(\d{4})>")
Unit = Literal["pct", "ratio", "usd"]
Formula = Callable[[int], str]  # fiscal year -> formula


@dataclass(frozen=True)
class Query:
    ticker: str
    company: str
    label: str  # "inventory turnover ratio"
    formulas: tuple[tuple[int, str], ...]  # one, or one for each year of a table
    unit: Unit
    decimals: int
    period: str  # "fiscal 2022"
    # Growth only: for each formula the figure of the first year, which must be above zero.
    bases: tuple[str, ...] = ()
    root: int = 0  # a yearly growth rate over this many years: value ** (1 / root) - 1
    points: bool = False  # a change between two percentages
    year_end: date | None = None  # the last day of the last year, when the question names it
    said_percent: bool = True  # False: a rounding is asked for, but not whether in percent

    @property
    def needs(self) -> set[tuple[str, int]]:
        return {(k, int(y)) for _, f in self.formulas for k, y in OPERAND.findall(f)}


# Item -> how a question or a definition may name it. Specific names come first.
_ITEMS: tuple[tuple[str, str], ...] = (
    (r"(?:net )?cash (?:flows? )?(?:generated |provided )?(?:by |from )?(?:operations|operating"
     r" activities)|operating cash flows?|cfo\b", "operating_cash_flow"),
    (r"capex|capital expenditures?|capital spending|purchases? of property,?(?: plant,?)?"
     r" (?:and|&) equipment", "capex"),
    (r"(?:depreciation(?:,? depletion)?,? (?:and|&) amortization|d ?& ?a)(?: expenses?)?",
     "depreciation"),
    (r"(?:total )?(?:cash )?dividends(?: paid)?", "dividends"),
    (r"gross profits?", "gross_profit"),
    (r"(?:unadjusted )?operating (?:income|profit)|ebit\b|income from operations",
     "operating_income"),
    (r"income tax(?:es)?(?: expenses?)?|tax expenses?", "income_tax"),
    (r"(?:income|earnings|profit) before (?:income )?tax(?:es)?|pre-?tax (?:income|profit)|ebt\b",
     "pretax_income"),
    (r"(?:net (?:income|earnings|profits?))(?: attributable to (?:common )?shareholders)?",
     "net_income"),
    (r"(?:total )?(?:cogs|costs? of (?:goods sold|sales|revenues?))", "cogs"),
    (r"r ?& ?d(?: expenses?| spending)?|research (?:and|&) development(?: expenses?)?", "rnd"),
    (r"(?:total )?(?:net )?(?:revenues?|sales)", "revenue"),
    (r"(?:total )?current assets", "current_assets"),
    (r"(?:total )?current liabilities", "current_liabilities"),
    (r"total assets|assets", "total_assets"),
    (r"(?:total )?(?:net )?inventor(?:y|ies)", "inventory"),
    (r"(?:net )?(?:pp ?& ?n?e|ppn?e|fixed assets|property,?(?: plant,?)? (?:and|&) equipment)"
     r"(?:, net)?", "ppe"),
    (r"(?:net )?(?:accounts receivables?|a/?r\b|trade receivables)", "accounts_receivable"),
    (r"accounts payables?|a/?p\b|trade payables", "accounts_payable"),
    (r"cash(?: (?:and|&) (?:cash )?equivalents)?", "cash"),
)  # fmt: skip

# Name -> (usual formula in words, unit). "average" is of the year and the year before.
NAMED: tuple[tuple[str, str, str, Unit], ...] = (
    ("operating cash flow ratio", r"operating cash flow ratio",
     "operating cash flow / current liabilities", "ratio"),
    ("free cash flow margin", r"(?:free cash flow|fcf) margin",
     "(operating cash flow - capex) / revenue", "pct"),
    ("free cash flow", r"free cash flows?|fcf", "operating cash flow - capex", "usd"),
    ("cash conversion cycle", r"cash conversion cycle|ccc",
     "365 * average inventory / cogs + 365 * average accounts receivable / revenue"
     " - 365 * average accounts payable / (cogs + change in inventory)", "ratio"),
    ("days inventory outstanding", r"days (?:of )?inventory(?: outstanding| on hand)?|dio",
     "365 * average inventory / cogs", "ratio"),
    ("days sales outstanding", r"days sales outstanding|dso",
     "365 * average accounts receivable / revenue", "ratio"),
    ("days payable outstanding", r"days payables? outstanding|dpo",
     "365 * average accounts payable / (cogs + change in inventory)", "ratio"),
    ("fixed asset turnover ratio", r"fixed assets? turnover(?: ratio)?",
     "revenue / average ppe", "ratio"),
    ("inventory turnover ratio", r"inventory turnover(?: ratio)?|inventory turns",
     "cogs / average inventory", "ratio"),
    ("receivables turnover ratio", r"(?:accounts )?receivables? turnover(?: ratio)?",
     "revenue / average accounts receivable", "ratio"),
    ("asset turnover ratio", r"(?:total )?assets? turnover(?: ratio)?",
     "revenue / average total assets", "ratio"),
    ("return on assets", r"return on (?:total |average )?assets(?: ratio)?|roa",
     "net income / average total assets", "pct"),
    ("quick ratio", r"quick ratio|acid[- ]test(?: ratio)?",
     "(current assets - inventory) / current liabilities", "ratio"),
    ("current ratio", r"current ratio|working capital ratio",
     "current assets / current liabilities", "ratio"),
    ("net working capital", r"(?:net )?working capital",
     "current assets - current liabilities", "usd"),
    ("dividend payout ratio", r"(?:dividend )?payout ratio", "dividends / net income", "pct"),
    ("retention ratio", r"retention ratio", "(net income - dividends) / net income", "pct"),
    ("effective tax rate", r"(?:effective )?(?:income )?tax rate",
     "income tax / pretax income", "pct"),
    ("EBITDA", r"(?:unadjusted )?ebitda", "operating income + depreciation and amortization",
     "usd"),
    ("gross margin", r"gross (?:profit )?margin", "gross profit / revenue", "pct"),
    ("operating margin", r"(?:unadjusted )?operating (?:(?:income|profit) )?margin",
     "operating income / revenue", "pct"),
    ("net profit margin", r"net (?:profit |income )?margin", "net income / revenue", "pct"),
)  # fmt: skip

_OF_REVENUE = r"(?:as (?:a )?)?(?:%|percent(?:age)?) of (?:total )?(?:net )?(?:revenues?|sales)"
_FY = (
    r"(?:in |for |of |at (?:the )?(?:year[- ]end|end of) )?"
    r"(?:fiscal (?:year )?|fy ?)?((?:19|20)\d{2})"
)
_OPERATORS: tuple[tuple[str, str], ...] = (
    (r"divided by|over\b|\u00f7|/", " / "),
    (r"times\b|multiplied by|\u00d7|\*|x(?= )", " * "),
    (r"minus\b|less\b|-|\u2013|\u2212", " - "),
    (r"plus\b|\+", " + "),
    (r"[(\[]", " ( "),
    (r"[)\]]", " ) "),
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?(?![\d,]*%)")
_SKIP = re.compile(r"(?:the|a|an|total|of|in|for|and(?= ?$)|its|,|\.|:|;)(?=\W|$)|[,.;:]")


class NotUnderstood(ValueError):
    pass


def _match(names: str, text: str, at: int) -> re.Match[str] | None:
    m = re.compile(rf"(?:{names})(?![a-z])").match(text, at)
    return m if m and m.end() > at else None


def _operand(key: str, year: int) -> str:
    return f"<{key}@{year}>"


def _mean(parts: Iterable[str]) -> str:
    texts = list(parts)
    return f"(({' + '.join(texts)}) / {len(texts)})" if len(texts) > 1 else texts[0]


class _Reader:
    """Reads a formula written in words: "365 * average inventory / cogs"."""

    def __init__(self, own: Mapping[str, str] | None = None) -> None:
        self.own = dict(own or {})  # terms that the question itself defines
        self.used: set[str] = set()  # those that the formula needed

    def formula(self, words: str, year: int, depth: int = 0) -> str:
        if depth > 3:
            raise NotUnderstood(words)
        out: list[str] = []
        at = 0
        while at < len(words):
            if words[at].isspace():
                at += 1
                continue
            at, piece = self._next(words, at, year, depth)
            if piece:
                out.append(piece)
        text = re.sub(r"\s+", " ", " ".join(out)).replace("( ", "(").replace(" )", ")").strip()
        if not text:
            raise NotUnderstood(words)
        return text

    def _next(self, words: str, at: int, year: int, depth: int) -> tuple[int, str]:
        average = re.compile(r"(?:the )?average (?:of )?(?:the )?(?:net |total )?(?=\w)").match(
            words, at
        )
        change = re.compile(r"(?:the )?change in (?:the )?").match(words, at)
        for opening in (average, change):
            if opening is None:
                continue
            term = self._term(words, opening.end(), depth)
            if term is None and opening is average:  # "average net pp&e", "average total assets"
                plain = re.compile(r"(?:the )?average (?:of )?(?:the )?").match(words, at)
                term = self._term(words, plain.end(), depth) if plain else None
            if term is None:
                raise NotUnderstood(words)
            end, build = term
            span = re.compile(rf"\s*(?:between|from|of|for|in)? ?{_FY} ?(?:and|to|-|\u2013) ?{_FY}")
            years = span.match(words, end)
            first, last = (int(years[1]), int(years[2])) if years else (year - 1, year)
            end = years.end() if years else end
            if last <= first:
                raise NotUnderstood(words)
            if opening is change:
                return end, f"({build(last)} - {build(first)})"
            return end, _mean(build(y) for y in range(first, last + 1))
        dated = re.compile(_FY + r" ").match(words, at)
        start = dated.end() if dated else at
        term = self._term(words, start, depth)
        if term is not None:
            end, build = term
            after = re.compile(r"\s*" + _FY).match(words, end) if not dated else None
            when = int(dated[1]) if dated else int(after[1]) if after else year
            return after.end() if after else end, build(when)
        for pattern, operator in _OPERATORS:
            if m := re.compile(pattern).match(words, at):
                return m.end(), operator
        if number := _NUMBER.match(words, at):
            if YEAR.fullmatch(number[0]):
                raise NotUnderstood(words)
            return number.end(), number[0]
        if skip := _SKIP.match(words, at):
            return skip.end(), ""
        raise NotUnderstood(words[at:])

    def _term(self, words: str, at: int, depth: int) -> tuple[int, Formula] | None:
        """An item, a ratio that has a name, or a term that the question defines."""
        for name, definition in self.own.items():
            if m := _match(re.escape(name), words, at):
                self.used.add(name)
                others = {k: v for k, v in self.own.items() if k != name}
                return m.end(), partial(_Reader(others)._inner, definition, depth)
        for _, names, definition, _unit in NAMED:
            if m := _match(names, words, at):
                return m.end(), partial(_Reader()._inner, definition, depth)
        for names, key in _ITEMS:
            if m := _match(names, words, at):
                return m.end(), partial(_operand, key)
        return None

    def _inner(self, definition: str, depth: int, year: int) -> str:
        return f"({self.formula(definition, year, depth + 1)})"


# ---- the question -----------------------------------------------------------------------

_DEFINED = re.compile(
    r"(?:^|(?<=[.?!;] ))(?:here,? )?(?:the )?(?P<name>[a-z0-9][a-z0-9&%' -]{1,60}?)(?: here)? "
    r"(?:is|are) (?:defined|calculated|computed) as:? (?P<formula>.+?)(?=\.(?: |$)|$)"
    r"|(?:^|(?<=[.?!;] ))define (?P<name2>[a-z0-9][a-z0-9&%' -]{1,60}?) as:? "
    r"(?P<formula2>.+?)(?=\.(?: |$)|$)"
)
# "(using cash dividends paid and net income)": names the items, not how they combine.
_USING = re.compile(
    r"\((?:using|based on) (?P<items>[^()]*)\)"
    r"|(?:^|(?<=[.?!;] ))(?:calculate|compute) (?P<name>[a-z0-9][a-z0-9&%' -]{1,60}?) using "
    r"(?P<items2>.+?)(?=\.(?: |$)|$)"
)
_WRITTEN_AS = re.compile(
    r",? (?:as (?:a |an )?(?:%|percent(?:age)?)|in (?:%|percent|(?:usd|us\$|\$)(?: \w+)?))$"
)
_FROM_PRIOR_YEAR = re.compile(
    r"(?:the )?(?:(?:%|percent(?:age)?) )?change in (?P<item>.+) from the (?:prior|previous) year"
)
_MEAN_OF = re.compile(r"(?:the )?average of (?P<item>.+?) for (?P<years>[\d, and]+)")
# Not "(ap)" or "(us)", which can also be a region.
_SHORT_FOR = (
    r"(?:dpo|dso|dio|ccc|roa|fcf|ocf|cfo|cogs|capex|cagr|ebit|ebitda|ebt|pp&e|ppe|ppne|d&a"
    r"|r&d|p&l|yoy|nwc)"
)
_ABBREVIATED = re.compile(rf" \({_SHORT_FOR}\)")  # "days payable outstanding (DPO)"
_FROM_STATEMENT = re.compile(
    r"[(\[]from (?:the )?(?:cash flow statement|statement of cash flows|income statement"
    r"|balance sheet)[)\]]|\bfrom (?:the )?(?:cash flow statement|statement of cash flows"
    r"|income statement|balance sheet)"
)
_ASIDE = re.compile(
    r"\((?:in (?:units of )?(?:usd|us\$|\$|dollars|thousand|million|billion|percent|%)[^)]*"
    rf"|(?:as )?(?:a |an )?(?:%|percent(?:age)?)|formerly\b[^)]*|are|{_SHORT_FOR}"
    r"|(?:unadjusted )?ebitda|or (?:the )?exact number(?: if possible)?) *\)"
)
_IN_DOLLARS = re.compile(
    r"\bin (?:units of )?(?:usd|us\$|\$|(?:us )?dollars|[mb]illions|thousands)|\((?:usd|us\$|\$)\)"
)
# "in USD millions", "in percent"
_IN_UNITS = re.compile(
    r"\bin (?:usd|us\$|\$|(?:us )?dollars)(?: (?:thousand|million|billion)s?)?(?= ?[?.,]|$)"
    r"|\bin (?:%|percent|days)(?= |[?.,]|$)"
    r"|\bin (?:thousand|million|billion)s?(?: of (?:us )?dollars| usd)?(?= ?[?.,]|$)"
)
_N_YEARS = r"(?P<n>\d+|two|three|four|five)[- ]years? "
_NUMBERS = {"two": 2, "three": 3, "four": 4, "five": 5}
_AVERAGE_OVER = re.compile(rf"\b(?:{_N_YEARS})?(?:average|mean|avg)\b(?: of)?")
_CAGR = re.compile(r"\b(?:cagr|compound(?:ed)? annual growth(?: rate)?)\b(?: (?:of|in))?")
_AGO = re.compile(rf"\b{_N_YEARS}")
_YEAR_ON_YEAR = re.compile(r"\b(?:year[- ](?:over|on)[- ]year|yoy|y/y)\b")
_GROWTH = re.compile(
    r"\b(?:(?:year[- ](?:over|on)[- ]year|yoy|y/y|annual|percent(?:age)?) |% )*"
    r"(?P<word>change|growth(?: rate)?)(?: (?:in|of))?\b(?: (?:year[- ](?:over|on)[- ]year|yoy))?"
)
# "how much did revenue grow in 2024" -> "what was revenue growth in 2024"
_DID_GROW = re.compile(
    r"\b(?:by )?how (?:much|fast) (?:did|has) (?P<item>\S.*?) gr(?:ow|own)\b(?: by)?"
)
_AVERAGE_GROWTH = re.compile(r"\b(?:average|avg|mean)(?: (?:annual|yearly))?\b", re.IGNORECASE)
# "FY2018 - FY2020", "for the year ended 2021", "at the end of 2021", "from 2016 to 2017"
_JOIN = r"(?:in|for|of|at|from|between|during|over|the|fiscal|fy|years?|end|ended|ending|as|to|and)"
_PERIOD = re.compile(
    rf"(?:\b{_JOIN}\b[- ]?)*\b(?:19|20)\d{{2}}\b"
    rf"(?:(?:\s|[,&/\u2013-]|\b(?:through|until|till|fiscal|fy|year|to|and|or|vs|in)\b)*"
    r"(?:19|20)\d{2}\b)*"
)
# "for the year ended January 1, 2023", which can belong to fiscal 2022. "On February 28, 2022"
# can be a day within the year.
_MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]  # fmt: skip
_YEAR_ENDED = re.compile(
    rf"(?<=ended )(?P<month>{'|'.join(_MONTHS)}) (?P<day>\d{{1,2}}),? (?P<year>(?:19|20)\d{{2}})\b"
    r"|(?<=ended )(?P<iso>(?:19|20)\d{2}-\d{2}-\d{2})\b"
)
# "in 2021 and 2022", but not "between 2021 and 2022"
_LISTED_YEARS = re.compile(
    r"(?<!between )\b(?:19|20)\d{2}\s*(?:,|&|and|or)\s*(?:in )?(?:19|20)\d{2}\b"
)
_EACH_YEAR = re.compile(r"\b(?:for |in )?(?:each|every|per|by) (?:fiscal )?year\b|\bover time\b")
_WHOLE_PERIOD = re.compile(r"\bover the whole period\b")
_LEAD = re.compile(
    r"^(?:(?:(?:and|so|hey|hi|please|can you|could you|tell me|give me|show me|calculate"
    r"|compute|work out"
    r"|compare|list|plot|chart"
    r"|what(?:'s| is| was| were| are)?|whats|how (?:much|high|low|large) (?:is|was|were)|the|its"
    r"|their|a|an|did|does|do|company's|of|for|in|have|report|value)(?= |$)|[,.;:-]) ?)+"
)
_TAIL = re.compile(
    r"(?: ?(?:(?<= )(?:for|of|in|the|did|have|report|reported|at|on|a|an|was|is|be|please"
    r"|company|over|during|value)$|[,.;:-]$))+"
)
_SENTENCE = re.compile(r"(?<=[.?!])\s+|:\s+|,\s+(?=what\b|how\b)")
_WORD = re.compile(r"[a-z0-9]+(?:[&'-][a-z0-9]+)*")
_WORDY = frozenset(
    {"need", "reasonable", "approximation", "exact", "number", "if", "possible", "financial"}
    | {"metric", "help", "out", "answers", "find", "extract", "directly", "clearly", "solve", "it"}
)
_ROUND = re.compile(r"\b(one|two|three|\d) decimal")
_ROUNDED = re.compile(r",? (?:and )?rounded (?:off )?to \w+ decimals?(?: places?)?")
_COUNT = {"one": 1, "two": 2, "three": 3}


def _definitions(text: str) -> tuple[dict[str, str], str]:
    """The terms that the question defines, and the question without the definitions."""
    own: dict[str, str] = {}
    for m in _DEFINED.finditer(text):
        name, formula = m["name"] or m["name2"], m["formula"] or m["formula2"]
        own[name.strip()] = _WRITTEN_AS.sub("", formula).strip()
    return own, _DEFINED.sub(" ", text)


def _usual(own: dict[str, str], years: tuple[int, ...]) -> dict[str, str]:
    """Definitions without those that only spell out what "growth" and "3-year average" mean."""
    out = {}
    for name, formula in own.items():
        growth, change = _GROWTH.search(name), _FROM_PRIOR_YEAR.fullmatch(formula)
        if growth and change:
            item = _without_growth(name, growth)
            if _items_named(item) != _items_named(change["item"]):
                raise NotUnderstood(formula)
            continue
        average, mean = _AVERAGE_OVER.match(name), _MEAN_OF.fullmatch(formula)
        if average and mean:
            if years_in(mean["years"]) != set(years):
                raise NotUnderstood(formula)
            out[name[average.end() :].strip()] = mean["item"]
            continue
        out[name] = formula
    return out


def _items_named(text: str) -> set[str]:
    found = set()
    reader = _Reader()
    for part in re.split(r"\band\b(?! (?:amortization|development|equipment|cash))|,|&(?= )", text):
        if part.strip():
            found |= {k for k, _ in OPERAND.findall(reader.formula(part.strip(), 2000))}
    return found


def read(question: str, ticker: str, companies: Mapping[str, str]) -> Query | None:
    """The ratio, difference or average the question asks for, or None if it is not certain."""
    try:
        found = _read(question, ticker, companies)
    except (NotUnderstood, CalculationError):
        found = None
    if found is None:  # "what percent of sales did it keep as operating profit in 2022"
        asked = asked_item(question, ticker, companies)
        one = len(years_in(question)) == 1
        if asked is not None and one and asked.key in COMPUTED and asked.year is not None:
            found = _read(f"{asked.label} in {asked.year}", ticker, companies)
    if found is not None and found.unit != "usd" and _IN_DOLLARS.search(question.lower()):
        return None  # "gross margin in dollars" is the gross profit
    return found


def _read(question: str, ticker: str, companies: Mapping[str, str]) -> Query | None:
    text = _without_company(question, ticker, companies)
    text = re.sub(r"\bfy ?(?=(?:19|20)\d{2}\b)|\(s\)", "", in_full(text))
    text = _DID_GROW.sub(r"what was \g<item> growth", text)
    ended = [_date(m) for m in _YEAR_ENDED.finditer(text)]
    if len(ended) > 1:
        return None
    if ended:
        text = _YEAR_ENDED.sub(str(fiscal_year_of(ended[0].isoformat())), text)
    text = _FROM_STATEMENT.sub(" ", text)
    own, text = _definitions(_ABBREVIATED.sub("", text))
    stated: list[tuple[str | None, set[str]]] = [
        (m["name"], _items_named(m["items"] or m["items2"])) for m in _USING.finditer(text)
    ]
    text = _USING.sub(" ", text)
    percent = re.search(r"%|\bpercent", text) is not None
    text = _IN_UNITS.sub(" ", _ASIDE.sub(" ", text))
    rounding = _ROUND.search(text)
    text = _ROUNDED.sub("", text)
    main = _question_in(_HOW_TO_ANSWER.sub(" ", text))
    if main is None:
        return None
    several = several_years(main)
    named = years_in(main)
    years = several[0] if several else tuple(named)
    if not years or (len(named) > 1 and several is None):
        return None
    listed_years = _LISTED_YEARS.search(main) is not None
    each_year = _EACH_YEAR.search(main) is not None or listed_years
    whole_period = _WHOLE_PERIOD.search(main) is not None
    main = _WHOLE_PERIOD.sub(" ", _EACH_YEAR.sub(" ", main))
    main = _tidy(_PERIOD.sub(" ", main).replace("?", " "))

    average = _AVERAGE_OVER.search(main)
    if average and len(years) == 1:
        if average["n"]:  # "the 3-year average in 2022"
            years = tuple(range(years[0] - _count(average["n"]) + 1, years[0] + 1))
        else:
            average = None
    own = _usual(own, years)
    cagr = _CAGR.search(main)
    growth = None if cagr else _GROWTH.search(main)
    if average and (cagr or growth):
        return None
    if average:
        if average["n"] and _count(average["n"]) != len(years):
            return None
        main = _AVERAGE_OVER.sub(" ", main, count=1)
    if cagr:
        main = _CAGR.sub(" ", main)
        ago = _AGO.search(main)
        if ago and len(years) == 1:  # "the 5-year CAGR to 2024"
            years = (years[0] - _count(ago["n"]), years[0])
        if ago and _count(ago["n"]) != years[-1] - years[0]:
            return None
        main = _AGO.sub(" ", main)
    if growth:
        main = _without_growth(main, growth)
    main = _tidy(main)
    if re.search(r"\d", main):  # "2022-12-31" is not a subtraction
        return None
    main = re.sub(r"(?<=margin) percent(?:age)?$", "", main)
    if not main:
        return None

    label, words, unit = _formula_for(main, own)
    reader = _Reader(own)

    def formula(year: int) -> str:
        text = reader.formula(words, year)
        return text if OPERAND.fullmatch(text) else f"({text})"

    sample = formula(2000)
    if own and not reader.used:  # it defines something else than it asks for
        return None
    for name, items in stated:
        meant = reader.formula(name, 2000) if name else sample
        if items != {k for k, _ in OPERAND.findall(meant)}:
            return None
    # "average inventory in 2021" does not say over which years or months.
    if re.search(r"\baverage\b", main) and not re.search(r"/|divided by|\*|times", main):
        return None
    plain = OPERAND.fullmatch(sample) is not None
    if unit == "ratio" and percent:
        unit = "pct"
    decimals = {"pct": 1, "ratio": 2, "usd": 0}[unit]
    first, last = years[0], years[-1]
    bases: tuple[str, ...] = ()
    period = f"fiscal {last}"
    points = False
    root = 0
    if cagr:
        if len(years) < 2 or unit != "usd":
            return None
        bases, root = (formula(first),), last - first
        formulas: tuple[tuple[int, str], ...] = ((last, f"{formula(last)} / {bases[0]}"),)
        label, period, unit, decimals = f"{label} CAGR", f"fiscal {first} to {last}", "pct", 1
    elif growth:
        if unit == "usd" and growth["word"] == "change" and not percent:
            return None  # in dollars or in percent
        if each_year and len(years) > 1:
            if unit != "usd" or whole_period:
                return None
            pairs = [(y, y - 1) for y in years]
            period = f"fiscal {_span(years)}"
        elif len(years) > 2 and unit == "usd" and not whole_period:
            return None  # one growth rate, or one for each year? (growth_choices asks)
        else:
            pairs = [(last, first if len(years) > 1 else last - 1)]
            period = f"fiscal {pairs[0][1]} to {last}"
        now, before = formula(last), formula(pairs[0][1])
        if unit == "usd":
            bases = tuple(formula(start) for _, start in pairs)
            formulas = tuple(
                (end, f"({formula(end)} - {base}) / {base}")
                for (end, _), base in zip(pairs, bases, strict=True)
            )
            label, unit, decimals = f"{label} growth", "pct", 1
        else:
            formulas = ((last, f"{now} - {before}"),)
            label, points = f"change in {label}", unit == "pct"
    elif average:
        formulas = ((last, _mean(formula(y) for y in years)),)
        label, period = f"average {label}", f"fiscal {_span(years)}"
    elif plain:
        # One reported figure is read in the report, and checked; finsight.sec.series lists
        # the figures of several years.
        return None
    elif len(years) > 1 and unit == "usd" and main.startswith("total "):
        return None  # the sum of the years, or each year?
    else:
        formulas = tuple((y, formula(y)) for y in years)
        period = f"fiscal {_span(years)}"
    if rounding and unit != "usd":
        decimals = _COUNT.get(rounding[1]) or int(rounding[1])
    return Query(
        ticker,
        companies[ticker],
        label,
        formulas,
        unit,
        decimals,
        period,
        bases=bases,
        root=root,
        points=points,
        year_end=ended[0] if ended else None,
        said_percent=percent or not rounding,
    )


def growth_choices(question: str, ticker: str, companies: Mapping[str, str]) -> list[str]:
    """For "Apple revenue growth from 2020 to 2024", which can mean one growth rate or one for
    each year: a question for each meaning. Empty when the question is clear."""
    several = several_years(question)
    if several is None or read(question, ticker, companies) is not None:
        return []
    # The average growth of several years can be the CAGR too, so it gets the same choices.
    plain = _AVERAGE_GROWTH.sub(" ", question).rstrip(" ?.")
    total = read(f"{plain} over the whole period", ticker, companies)
    if total is None or not total.label.endswith(" growth"):
        return []
    first, last = several[0][0], several[0][-1]
    name, item = companies[ticker], total.label
    choices = [
        f"{name} {item} over the whole period from {first} to {last}",
        f"{name} {item} in each year from {first + 1} to {last}",
        f"{name} {item.removesuffix(' growth')} CAGR from {first} to {last}",
    ]
    return [c for c in choices if read(c, ticker, companies) is not None]


def _date(m: re.Match[str]) -> date:
    try:
        if m["iso"]:
            return date.fromisoformat(m["iso"])
        return date(int(m["year"]), _MONTHS.index(m["month"]) + 1, int(m["day"]))
    except ValueError as e:  # February 30
        raise NotUnderstood(m[0]) from e


def _without_company(question: str, ticker: str, companies: Mapping[str, str]) -> str:
    """In lower case and without the company's name, also where only its first word is
    known as its name ("MGM Resorts")."""
    text = re.sub(r"\s+", " ", question.replace("\u2019", "'")).strip()
    first, *others = short_name(companies[ticker]).split() or [""]
    if others and first in (ticker.lower(), *name_variants(ticker, companies[ticker])):
        rest = "|".join(map(re.escape, others))
        text = re.sub(rf"\b{re.escape(first)}(?:[ -](?:{rest})\b)+", ticker, text, flags=re.I)
    text = re.sub(
        rf"\b{re.escape(ticker)},? (?:inc|corp|co|plc|ltd)\b\.?", ticker, text, flags=re.I
    )
    text = without_names(text, [ticker], dict(companies)).lower()
    return re.sub(r"\s+", " ", re.sub(r"(?:(?<= )|^)(?:'?s\b|'(?= ))", " ", text)).strip()


# How a question may ask to be answered, as whole phrases: a single word such as "us" or "not"
# can change what is asked.
_HOW_TO_ANSWER = re.compile(
    r"\bin agreement with the information\b|\btaking into account the information\b"
    r"|\bconsidering the (?:data|information)\b|\baddress the question\b"
    r"|\badopting the perspective\b|\bhelp us compute it\b|\bin units of(?= percent)"
    r"|\byou are an investment banker and your only resources? to answer\b"
    r"|\bas if you are an equity research analyst\b"
    r"|\band have lost internet connection so you do not have access to"
    r" financial metric providers\b"
)


def _question_in(text: str) -> str | None:
    """The one sentence that names the item. The others may only say how to answer."""
    found = [
        sentence
        for sentence in _SENTENCE.split(text)
        if set(_WORD.findall(YEAR.sub(" ", sentence))) - FRAMING - WITHOUT_MEANING - _WORDY
    ]
    return found[0] if len(found) == 1 else None


def _tidy(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return _TAIL.sub("", _LEAD.sub("", text)).strip()


def _without_growth(text: str, growth: re.Match[str]) -> str:
    return _tidy(_YEAR_ON_YEAR.sub(" ", text[: growth.start()] + " " + text[growth.end() :]))


def _count(word: str) -> int:
    return _NUMBERS.get(word) or int(word)


def _span(years: tuple[int, ...]) -> str:
    if len(years) > 1 and years[-1] - years[0] == len(years) - 1:
        return f"{years[0]}\u2013{years[-1]}"
    return listed(years)


def _formula_for(main: str, own: Mapping[str, str]) -> tuple[str, str, Unit]:
    """(label, formula in words, unit) of the item that a question asks for."""
    share = re.fullmatch(rf"(.+?) (?:{_OF_REVENUE}|(?:% |percent(?:age)? )?margin)", main)
    if main in own and share:
        return main, main, "pct"
    for label, names, definition, unit in NAMED:
        if re.fullmatch(names, main):
            # "What is the DPO? Days payable outstanding is defined as ..."
            defined = next((n for n in own if re.fullmatch(names, n)), None)
            if defined is None:
                return label, definition, unit
            own_unit = _unit(defined, own)
            return label, defined, "pct" if (own_unit, unit) == ("ratio", "pct") else own_unit
    if share:
        return main.replace("% margin", "margin"), f"({share[1]}) / revenue", "pct"
    return main, main, _unit(main, own)


def _unit(words: str, own: Mapping[str, str]) -> Unit:
    """usd or ratio: what happens to the result when every figure is doubled."""
    formula = _Reader(own).formula(words, 2000)
    keys = sorted(set(OPERAND.findall(formula)))
    values = {k: 3.0 + 1.7 * i for i, k in enumerate(keys)}
    once, twice = (evaluate_with(formula, {k: f * v for k, v in values.items()}) for f in (1, 2))
    if abs(twice - once) < 1e-9 * max(abs(once), 1):
        return "ratio"
    if abs(twice - 2 * once) < 1e-9 * max(abs(once), 1):
        return "usd"
    raise NotUnderstood(words)


def evaluate_with(formula: str, values: Mapping[Any, float]) -> float:
    names = {f"V{i}": v for i, v in enumerate(values.values())}
    lookup = {k: f"V{i}" for i, k in enumerate(values)}
    return evaluate(OPERAND.sub(lambda m: lookup[m[1], m[2]], formula), names)
