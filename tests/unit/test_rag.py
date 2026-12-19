from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import httpx
import numpy as np
import pytest

from finsight.rag.edgar import EdgarClient, EdgarError
from finsight.rag.index import Chunk, HybridIndex, Vector, tokenize
from finsight.rag.parse import chunk_text, html_to_text, split_sections
from finsight.rag.retriever import LibraryRetriever, detect_tickers, detect_year
from finsight.schemas import Filters

# --------------------------------------------------------------------------- #
# A deterministic embedder: bag of hashed words. Similar words -> similar vectors,
# good enough to test ranking logic without downloading a model.
# --------------------------------------------------------------------------- #


class HashEmbedder:
    name = "hash-64"

    def _vec(self, text: str) -> Vector:
        v = np.zeros(64, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts: Sequence[str]) -> Vector:
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._vec(text)


CHUNKS = [
    Chunk("a1", "AAPL", "Apple Inc.", 2023, "Item 7. MD&A", "iPhone net sales grew in fiscal 2023"),
    Chunk("a2", "AAPL", "Apple Inc.", 2023, "Item 1A. Risk Factors", "supply chain risk in Asia"),
    Chunk("m1", "MSFT", "MICROSOFT CORP", 2023, "Item 7. MD&A", "Azure cloud revenue grew 29%"),
    Chunk("m2", "MSFT", "MICROSOFT CORP", 2022, "Item 7. MD&A", "Azure cloud revenue grew 40%"),
]


@pytest.fixture
def index() -> HybridIndex:
    return HybridIndex.build(CHUNKS, HashEmbedder())


# --------------------------------------------------------------------------- #
# parse
# --------------------------------------------------------------------------- #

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


def test_chunk_text_packs_paragraphs_and_splits_long_ones() -> None:
    text = "a b c\n\nd e\n\n" + " ".join(f"w{i}" for i in range(25))
    chunks = chunk_text(text, max_words=10, overlap_words=2)
    assert chunks[0] == "a b c\nd e"
    long_parts = chunks[1:]
    assert long_parts[0].split()[0] == "w0" and long_parts[1].split()[0] == "w8"
    assert long_parts[-1].split()[-1] == "w24"


# --------------------------------------------------------------------------- #
# index
# --------------------------------------------------------------------------- #


def test_search_ranks_relevant_chunk_first(index: HybridIndex) -> None:
    hits = index.search("supply chain risk", k=2)
    assert hits[0].chunk.id == "a2"


def test_search_filters_by_ticker_and_year(index: HybridIndex) -> None:
    hits = index.search("Azure cloud revenue", tickers=["msft"], year=2022)
    assert [h.chunk.id for h in hits] == ["m2"]
    assert index.search("anything", tickers=["TSLA"]) == []


def test_save_and_load_roundtrip(index: HybridIndex, tmp_path: Path) -> None:
    index.save(tmp_path)
    loaded = HybridIndex.load(tmp_path, HashEmbedder())
    assert [c.id for c in loaded.chunks] == [c.id for c in CHUNKS]
    assert np.allclose(loaded.embeddings, index.embeddings)


def test_load_rejects_other_embedder(index: HybridIndex, tmp_path: Path) -> None:
    index.save(tmp_path)
    other = HashEmbedder()
    other.name = "different"
    with pytest.raises(ValueError, match="built with"):
        HybridIndex.load(tmp_path, other)


def test_empty_index() -> None:
    assert HybridIndex.build([], HashEmbedder()).search("x") == []


def test_chunk_label() -> None:
    assert CHUNKS[0].label == "AAPL 10-K FY2023, Item 7. MD&A"


# --------------------------------------------------------------------------- #
# retriever
# --------------------------------------------------------------------------- #


def test_detect_tickers_by_symbol_and_name() -> None:
    companies = {"AAPL": "Apple Inc.", "MSFT": "MICROSOFT CORP", "T": "AT&T Inc."}
    assert detect_tickers("How did Apple's sales change?", companies) == ["AAPL"]
    assert detect_tickers("MSFT cloud growth?", companies) == ["MSFT"]
    # one-letter ticker must not match inside words or lower-case text
    assert detect_tickers("what is the total?", companies) == []


def test_detect_year() -> None:
    assert detect_year("Revenue in FY2022?") == 2022
    assert detect_year("revenue in 2019 and 2020") == 2019
    assert detect_year("no year") is None


def test_retriever_uses_detected_company(index: HybridIndex) -> None:
    passages = LibraryRetriever(index, min_similarity=0.0).retrieve("Microsoft Azure growth", None)
    assert passages and all(p.source.startswith("MSFT") for p in passages)


def test_retriever_falls_back_when_year_missing(index: HybridIndex) -> None:
    r = LibraryRetriever(index, min_similarity=0.0)
    assert r.retrieve("Apple iPhone sales in 2019", None)  # no 2019 filing: search all years
    assert r.retrieve("iPhone sales", Filters(ticker="AAPL", year=2019)) == []  # explicit filter


def test_retriever_threshold_returns_nothing_for_unrelated(index: HybridIndex) -> None:
    assert LibraryRetriever(index, min_similarity=0.9).retrieve("bake sourdough bread", None) == []


# --------------------------------------------------------------------------- #
# EDGAR client (mocked HTTP)
# --------------------------------------------------------------------------- #


def edgar_handler(request: httpx.Request) -> httpx.Response:
    assert "@" in request.headers["User-Agent"]
    if request.url.path == "/files/company_tickers.json":
        return httpx.Response(
            200, json={"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}
        )
    if request.url.path == "/submissions/CIK0000320193.json":
        return httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "form": ["8-K", "10-K", "10-K"],
                        "accessionNumber": ["x", "0000320193-23-000106", "0000320193-22-000108"],
                        "primaryDocument": ["a.htm", "aapl-20230930.htm", "aapl-20220924.htm"],
                        "reportDate": ["2023-11-02", "2023-09-30", "2022-09-24"],
                    },
                    "files": [],
                }
            },
        )
    if request.url.path.endswith("aapl-20230930.htm"):
        return httpx.Response(200, text="<p>10-K body</p>")
    return httpx.Response(404)


def test_edgar_finds_and_fetches_10k() -> None:
    http = httpx.Client(transport=httpx.MockTransport(edgar_handler), base_url="https://sec.gov")
    client = EdgarClient("Test test@example.com", client=http, min_interval_s=0)
    ref = client.find_10k("aapl")
    assert (ref.fiscal_year, ref.accession) == (2023, "0000320193-23-000106")
    assert ref.url.endswith("/320193/000032019323000106/aapl-20230930.htm")
    assert "10-K body" in client.fetch_html(ref)
    assert client.find_10k("AAPL", 2022).primary_document == "aapl-20220924.htm"
    with pytest.raises(EdgarError):
        client.find_10k("AAPL", 2010)
    with pytest.raises(EdgarError, match="Unknown ticker"):
        client.lookup("ZZZZ")


def test_edgar_requires_contact_user_agent() -> None:
    with pytest.raises(EdgarError):
        EdgarClient("")
