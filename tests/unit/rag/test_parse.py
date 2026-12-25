"""finsight.rag.parse: 10-K HTML to sections and passages."""

from __future__ import annotations

from finsight.rag.parse import chunk_text, html_to_text, split_sections

HTML = """
<html><head><style>.x{}</style><title>t</title></head><body>
<div style="display:none"><ix:header>hidden xbrl</ix:header></div>
<p>Table of Contents</p>
<p>Item 1. Business</p><p>Item 1A. Risk Factors</p><p>Item 7. MD&amp;A</p>
<p>Item 1. Business</p>
<p>We design phones.</p><p>We also sell services.</p>
<p>Item 1A. Risk Factors</p>
<p>Supply chain risk is significant.</p>
<p>ITEM 7. Management's Discussion</p>
<table><tr><td>Revenue</td><td>$383,285</td></tr></table>
<script>evil()</script>
</body></html>
"""


def test_html_to_text_drops_hidden_and_scripts() -> None:
    text = html_to_text(HTML)
    assert "hidden xbrl" not in text and "evil" not in text and ".x{}" not in text
    assert "Revenue | $383,285" in text


def test_split_sections_skips_table_of_contents() -> None:
    sections = {s.item: s for s in split_sections(html_to_text(HTML))}
    assert set(sections) == {"1", "1A", "7"}
    assert "We design phones." in sections["1"].text
    assert "Supply chain" in sections["1A"].text
    assert sections["7"].title == "Management's Discussion and Analysis"


def test_split_sections_merges_running_page_headers() -> None:
    # Microsoft-style filing: the TOC, then "PART I / Item 1A" repeated on every page.
    text = (
        "Item 1.\nBusiness\n3\nItem 1A.\nRisk Factors\n10\nItem 7.\nMD&A\n30\n"
        "PART I\nItem 1\nITEM 1. BUSINESS\nWe make software.\n3\n"
        "PART I\nItem 1A\nITEM 1A. RISK FACTORS\nCyberattacks could hurt us.\n10\n"
        "PART I\nItem 1A\nCompetition is intense.\n11\n"
        "PART I\nItem 1A\nRegulation may change.\n12\n"
        "PART II\nItem 7\nITEM 7. MD&A\nRevenue grew 15%.\n30\n"
    )
    sections = {s.item: s for s in split_sections(text)}
    risk = sections["1A"].text
    assert "Cyberattacks" in risk and "Competition" in risk and "Regulation" in risk
    assert "PART I" not in risk and "\n11\n" not in risk
    assert "We make software." in sections["1"].text
    assert "Revenue grew 15%." in sections["7"].text


def test_split_sections_without_items() -> None:
    (only,) = split_sections("just some text")
    assert only.title == "Full document"


STATEMENTS = """Total liabilities and stockholders' equity | $ | 450,256 | $ | 595,281
See accompanying notes.
Alphabet Inc.
CONSOLIDATED STATEMENTS OF INCOME
(in millions, except per share amounts)
Year Ended December 31,
2023 | 2024 | 2025
Revenues | $ | 307,394 | $ | 350,018 | $ | 402,836
Cost of revenues | 133,332 | 146,306 | 162,535
Research and development | 45,427 | 49,326 | 61,087
Net income | $ | 73,795 | $ | 100,118 | $ | 132,170
See accompanying notes.
Our revenue grew because of advertising."""


def test_statements_start_a_chunk_and_keep_their_header() -> None:
    chunks = chunk_text(STATEMENTS, max_words=30, table_headers=True)
    revenue = next(c for c in chunks if "Revenues |" in c)
    assert revenue.startswith("CONSOLIDATED STATEMENTS OF INCOME")  # not in the balance sheet
    net = next(c for c in chunks if "Net income |" in c)
    assert net is not revenue
    assert all(
        "|" in c.splitlines()[-1] or "See accompanying" in c or "Our revenue" in c for c in chunks
    )
    # The continuation chunk repeats the title and the year row.
    assert net.startswith("CONSOLIDATED STATEMENTS OF INCOME") and "2023 | 2024 | 2025" in net
    # After "See accompanying notes." prose gets no table header.
    assert not chunks[-1].startswith("CONSOLIDATED") or "Our revenue" not in chunks[-1]
    # Off by default, so held-out corpora are unchanged.
    plain = chunk_text(STATEMENTS, max_words=30)
    assert not any(c.startswith("CONSOLIDATED") and "Net income |" in c for c in plain)


def test_chunk_text_packs_paragraphs_and_splits_long_ones() -> None:
    text = "a b c\n\nd e\n\n" + " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, max_words=10, overlap_words=2)
    assert chunks[0] == "a b c\nd e"
    long_parts = chunks[1:]
    assert long_parts[0].split()[0] == "w0" and long_parts[1].split()[0] == "w8"
    assert long_parts[-1].split()[-1] == "w24"
