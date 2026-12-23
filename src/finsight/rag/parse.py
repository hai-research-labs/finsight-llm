"""10-K HTML -> clean text -> sections (Item 1, 1A, 7, ...) -> word chunks.

Why sections: questions map to sections (risks -> Item 1A, results -> Item 7,
numbers -> Item 8), and the section name in a citation helps the user verify.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup

SECTION_TITLES = {
    "1": "Business",
    "1A": "Risk Factors",
    "1B": "Unresolved Staff Comments",
    "1C": "Cybersecurity",
    "2": "Properties",
    "3": "Legal Proceedings",
    "4": "Mine Safety Disclosures",
    "5": "Market for Common Equity",
    "6": "Reserved",
    "7": "Management's Discussion and Analysis",
    "7A": "Market Risk",
    "8": "Financial Statements",
    "9": "Changes in Accountants",
    "9A": "Controls and Procedures",
    "9B": "Other Information",
    "9C": "Foreign Jurisdictions",
    "10": "Directors and Governance",
    "11": "Executive Compensation",
    "12": "Security Ownership",
    "13": "Relationships and Transactions",
    "14": "Accountant Fees",
    "15": "Exhibits",
    "16": "Form 10-K Summary",
}

_ITEM = re.compile(
    r"^\s*item\s*(1[0-6]|[1-9][a-c]?)\s*[\.:\-\u2014\u2013]?",
    re.IGNORECASE | re.MULTILINE,
)


def html_to_text(html: str) -> str:
    """Visible text with paragraph breaks. Drops scripts, styles and hidden XBRL headers."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "head", "title", "meta"]):
        tag.decompose()
    for tag in soup.find_all(style=re.compile(r"display:\s*none", re.IGNORECASE)):
        tag.decompose()
    for tag in soup.find_all(re.compile(r"^ix:header$", re.IGNORECASE)):
        tag.decompose()

    # Block elements end a paragraph; table cells are separated by " | ".
    for cell in soup.find_all(["td", "th"]):
        cell.append(" | ")
    for block in soup.find_all(["p", "div", "tr", "br", "li", "h1", "h2", "h3", "h4", "table"]):
        block.append("\n")

    text = soup.get_text()
    text = text.replace("\xa0", " ")
    lines = [
        re.sub(r"[ \t|]+\|", " |", re.sub(r"[ \t]+", " ", ln)).strip(" |")
        for ln in text.split("\n")
    ]
    out: list[str] = []
    for ln in lines:
        if ln:
            out.append(ln)
        elif out and out[-1] != "":
            out.append("")
    return "\n".join(out).strip()


@dataclass(frozen=True)
class Section:
    item: str  # "1A"
    title: str  # "Risk Factors"
    text: str


# Running page headers and footers: "PART I", "Item 1A" (no title), "Item 1B, 1C", "42".
_PAGE_NOISE = re.compile(
    r"^\s*(?:part\s+[ivx]+|(?:part\s+[ivx]+\s*)?item\s*[0-9]{1,2}[a-c]?(?:\s*,\s*[0-9]{1,2}[a-c]?)*|\d{1,3})\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def split_sections(text: str) -> list[Section]:
    """Split on 'Item N.' headings.

    Two things make this harder than it looks:
    - The table of contents repeats every heading, so for each item the longest
      span wins (the real section, not the TOC line).
    - Some filers (Microsoft, for example) repeat "Item 1A" as a running header on
      every page. Consecutive headings of the same item are therefore merged into
      one span, and the header lines themselves are removed from the text.
    """
    matches = list(_ITEM.finditer(text))
    if not matches:
        return [Section(item="", title="Full document", text=text)]

    # Runs of consecutive matches with the same item: (item, start, end).
    runs: list[tuple[str, int, int]] = []
    for m, nxt in zip(matches, [*matches[1:], None], strict=True):
        item = m.group(1).upper()
        end = nxt.start() if nxt else len(text)
        if runs and runs[-1][0] == item:
            runs[-1] = (item, runs[-1][1], end)
        else:
            runs.append((item, m.start(), end))

    best: dict[str, str] = {}
    for item, start, end in runs:
        body = _clean_body(text[start:end])
        if len(body) > len(best.get(item, "")):
            best[item] = body

    order = list(SECTION_TITLES)
    items = sorted(best, key=lambda i: order.index(i) if i in order else len(order))
    return [Section(item=i, title=SECTION_TITLES.get(i, f"Item {i}"), text=best[i]) for i in items]


def _clean_body(body: str) -> str:
    body = _PAGE_NOISE.sub("", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


# A financial statement's title line: "CONSOLIDATED STATEMENTS OF INCOME",
# "Apple Inc. CONSOLIDATED BALANCE SHEETS" (no page number, so not a contents line).
_STATEMENT_TITLE = re.compile(
    r"^(?:[A-Za-z.,&' ]+\s)?consolidated\s+"
    r"(?:balance\s+sheets?|statements?\s+of\s+[A-Za-z ,'\u2019()-]+)$",
    re.IGNORECASE,
)
# The row naming a table's columns by year: "2023 | 2024 | 2025".
_YEAR_ROW = re.compile(r"(?:19|20)\d{2}.*\|.*(?:19|20)\d{2}")
_MAX_HEADER_LINES = 5


def _is_statement_title(line: str) -> bool:
    """Upper-case with an optional company name before it, or starting with
    "Consolidated": not a row label such as "Total amounts included on the
    Consolidated Statements of Income"."""
    if len(line.split()) > 12 or not _STATEMENT_TITLE.match(line):
        return False
    return line.isupper() or line.lower().startswith("consolidated")


def chunk_text(
    text: str, max_words: int = 300, overlap_words: int = 50, table_headers: bool = False
) -> list[str]:
    """Pack whole paragraphs into chunks of about max_words. A paragraph longer than
    max_words is cut into windows with overlap, so no sentence is lost at a boundary.

    With table_headers, a financial statement starts a new chunk, and a chunk that
    continues a statement's table repeats its title and year row. Otherwise the line
    "Revenues | 307,394 | 350,018" can end up in the previous statement's chunk, and
    rows in a continuation chunk have no years to tell their columns apart."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    count = 0
    header: list[str] = []  # title and column lines of the statement being read
    collecting = False

    def flush() -> None:
        nonlocal current, count
        if current:
            chunks.append("\n".join(current))
        current, count = [], 0

    for para in paragraphs:
        words = para.split()
        if table_headers and _is_statement_title(para):
            if current != header:  # a list of statement titles stays in one chunk
                flush()
            header, collecting = [para], True
            current.append(para)
            count += len(words)
            continue
        if len(words) > max_words:
            flush()
            header, collecting = [], False
            step = max_words - overlap_words
            for start in range(0, len(words), step):
                chunks.append(" ".join(words[start : start + max_words]))
                if start + max_words >= len(words):
                    break
            continue
        # A chunk holding only a statement's header never stands alone.
        if count + len(words) > max_words and current != header:
            flush()
            if header and not collecting and "|" in para:
                current = list(header)
                count = sum(len(h.split()) for h in header)
        current.append(para)
        count += len(words)
        if collecting:
            header.append(para)
            if _YEAR_ROW.search(para):
                collecting = False
            elif len(header) >= _MAX_HEADER_LINES:  # no year row: a contents list, not a table
                header, collecting = [], False
        if para.lower().startswith("see accompanying notes"):
            header, collecting = [], False
    flush()
    return chunks
