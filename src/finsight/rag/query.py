"""Query understanding for 10-K search: finance vocabulary and "is this a numbers question?".

Why: analysts ask "what was capex?", but the cash-flow statement says "Purchases of
property, plant and equipment". Keyword search cannot bridge that gap on its own,
and the dense model only partly does. Measured on FinanceBench (docs/engineering-log.md),
adding statement vocabulary and preferring number-heavy chunks for numeric questions
raised keyword-search recall@4 from about 5% to about 38%.

The rules are general accounting vocabulary, not tuned to individual questions.
"""

from __future__ import annotations

import re

# Question wording -> words that appear in the financial statements.
GLOSSARY: dict[str, str] = {
    r"\bcapex\b|capital expenditure": (
        "purchases of property plant and equipment capital expenditures"
    ),
    r"\bcogs\b|cost of goods sold": "cost of sales cost of revenue cost of goods sold",
    r"\bnet ar\b|accounts receivable": "accounts receivable net receivables",
    r"working capital|quick ratio|current ratio|liquidity": (
        "total current assets total current liabilities cash and cash equivalents"
    ),
    r"balance sheet|statement of financial position": (
        "consolidated balance sheets total assets total liabilities"
    ),
    r"cash flow": (
        "consolidated statements of cash flows net cash provided by operating activities "
        "investing financing"
    ),
    r"income statement|statement of income|statements? of operations|\bp&l\b": (
        "consolidated statements of operations income net revenue"
    ),
    r"ebitda": "operating income depreciation and amortization",
    # A margin needs its numerator and the revenue it is divided by, both rows of
    # the income statement ("Apple's operating margin": operating income / net sales).
    r"operating margin|operating income": "operating income total net sales revenue",
    r"net (?:profit )?margin|profit margin": "net income total net sales revenue",
    r"\bppn?e\b|pp&e|fixed assets?": "property plant and equipment net",
    r"inventor|\bdio\b": "inventories cost of sales",
    r"\bdpo\b|days payable": "accounts payable cost of sales",
    r"dividend": "dividends declared per share",
    r"effective tax rate": "effective tax rate provision for income taxes",
    r"gross margin|gross profit": "gross margin gross profit cost of sales",
    r"\brevenue\b|net sales|top line": "total net revenue net sales",
    r"(?<!gross )(?<!operating )\bprofits?\b|bottom line|net earnings": "net income",
    # The row is called "Net loss" or "Net income (loss)" after a loss.
    r"\bnet loss": "net loss net income",
    r"\bdebt\b|borrowing": "long-term debt borrowings notes",
}

# Questions whose answer is a figure from the statements.
_NUMERIC = re.compile(
    r"balance sheet|financial position|cash flow|income statement"
    r"|statements? of (income|operations)"
    r"|ratio|margin|capex|capital expenditure|turnover|cogs|working capital|\bdpo\b|\bdio\b"
    r"|ebitda|revenue|inventor|receivable|assets|liabilit"
    r"|income|profit|earnings|\bsales\b|\bcash\b|dividend|expense|research and development"
    r"|\bdebt\b|equity|\beps\b|per share|capital|(?:net|operating) loss",
    re.IGNORECASE,
)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


# The statement a line item is printed in, so "costco net income 2023" finds the income
# statement as "Using the income statement, ..." does.
_STATEMENT_OF: tuple[tuple[str, str], ...] = (
    (
        r"revenue|net sales|\bsales\b|income|profit|earnings|expense|research and development"
        r"|cost of|\beps\b|per share|(?:net|operating) loss",
        "consolidated statements of operations income",
    ),
    (
        r"assets|liabilit|equity|inventor|receivable|payable|\bdebt\b|cash and cash equivalents",
        "consolidated balance sheets",
    ),
    (
        r"cash flow|operating activities|capital expenditure|\bcapex\b|dividend|depreciation"
        r"|repurchase",
        "consolidated statements of cash flows",
    ),
)
_NAMES_STATEMENT = re.compile(
    r"income statement|balance sheet|cash flow statement|statements? of", re.IGNORECASE
)


# Everyday ways to ask for a line item -> the report's own words for it, and the
# statement it is printed in. People write "how much did nike spend on equipment",
# while the report says "purchases of property, plant and equipment".
_CASH_FLOW_WORDS = r"operations|operating|operates?|generat\w*|flows?|business"
_EVERYDAY: tuple[tuple[str, str, str], ...] = (
    (
        r"operating profit|earn\w* from (?:its |their )?operations",
        "operating income total net sales revenue",
        "consolidated statements of operations income",
    ),
    (
        r"\bsales\b|\b(?:sell|sold)\b",
        "total net revenue net sales",
        "consolidated statements of operations income",
    ),
    (
        r"\br ?& ?d\b|\bresearch\b|developing (?:new )?products",
        "research and development",
        "consolidated statements of operations income",
    ),
    (
        rf"\bcash\b.*\b(?:{_CASH_FLOW_WORDS})\b",
        "net cash provided by operating activities",
        "consolidated statements of cash flows",
    ),
    (
        rf"\bcash\b(?!.*\b(?:{_CASH_FLOW_WORDS}|dividends?|paid)\b)",
        "cash and cash equivalents",
        "consolidated balance sheets",
    ),
    (
        r"\b(?:how much|amount|spen[dt]|spending)\b"
        r".*\b(?:property|equipment|buildings|factories)\b",
        "purchases of property plant and equipment capital expenditures",
        "consolidated statements of cash flows",
    ),
    (r"\bassets\b", "total assets", "consolidated balance sheets"),
)


def expand_keywords(question: str) -> str:
    """The question for the keyword search, plus the report's words for what it asks:
    statement vocabulary for each finance term, the title of the statement each line item
    is printed in (unless the question names one), and the words for everyday phrases."""
    extra = [words for pattern, words in GLOSSARY.items() if re.search(pattern, question, re.I)]
    if not _NAMES_STATEMENT.search(question):
        extra += [title for pattern, title in _STATEMENT_OF if re.search(pattern, question, re.I)]
    for pattern, words, statement in _EVERYDAY:
        if re.search(pattern, question, re.I):
            extra += [words, statement]
    return " ".join([question, *extra])


def wants_figures(question: str) -> bool:
    """The answer is a figure from the statements, so passages with tables come first."""
    return bool(_NUMERIC.search(question)) or any(
        re.search(pattern, question, re.I) for pattern, _, _ in _EVERYDAY
    )


def numeric_density(text: str) -> float:
    """Numbers per word: high for financial-statement tables, low for prose."""
    words = len(text.split())
    return len(_NUMBER.findall(text)) / words if words else 0.0
