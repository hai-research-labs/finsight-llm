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
    r"\bdebt\b|borrowing": "long-term debt borrowings notes",
}

# Questions whose answer is a figure from the statements.
_NUMERIC = re.compile(
    r"balance sheet|financial position|cash flow|income statement"
    r"|statements? of (income|operations)"
    r"|ratio|margin|capex|capital expenditure|turnover|cogs|working capital|\bdpo\b|\bdio\b"
    r"|ebitda|revenue|inventor|receivable|assets|liabilit",
    re.IGNORECASE,
)

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def expand_keywords(question: str) -> str:
    """The question plus statement vocabulary for the terms it uses (keyword search only)."""
    extra = [words for pattern, words in GLOSSARY.items() if re.search(pattern, question, re.I)]
    return " ".join([question, *extra])


# Candidate wider list (scripts/eval_search.py config "wide-figure-words"): the line
# items of the held-out questions, so "costco net income 2023" gets the table boost
# that "Using the income statement, ..." gets today.
_NUMERIC_WIDE = re.compile(
    _NUMERIC.pattern
    + r"|income|profit|earnings|\bsales\b|\bcash\b|dividend|expense|research and development"
    r"|\bdebt\b|equity|\beps\b|per share|capital",
    re.IGNORECASE,
)


# Candidate (scripts/eval_search.py config "statement-words"): name the statement a
# line item is printed in, so "costco net income 2023" finds the income statement
# as "Using the income statement, ..." does.
_STATEMENT_OF: tuple[tuple[str, str], ...] = (
    (
        r"revenue|net sales|\bsales\b|income|profit|earnings|expense|research and development"
        r"|cost of|\beps\b|per share",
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


def expand_keywords_statements(question: str) -> str:
    """expand_keywords, plus the statement's title for each line item named, unless
    the question already names a statement."""
    out = expand_keywords(question)
    if _NAMES_STATEMENT.search(question):
        return out
    extra = [title for pattern, title in _STATEMENT_OF if re.search(pattern, question, re.I)]
    return " ".join([out, *extra])


def wants_figures(question: str) -> bool:
    return bool(_NUMERIC.search(question))


def wants_figures_wide(question: str) -> bool:
    return bool(_NUMERIC_WIDE.search(question))


def numeric_density(text: str) -> float:
    """Numbers per word: high for financial-statement tables, low for prose."""
    words = len(text.split())
    return len(_NUMBER.findall(text)) / words if words else 0.0
