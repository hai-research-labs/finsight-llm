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
from finsight.rag.query import expand_keywords, wants_figures
from finsight.rag.retriever import LibraryRetriever, detect_tickers, detect_year, without_names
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
    # plural / possessive without an apostrophe (typed on the live demo)
    assert detect_tickers("What are apples main risk factors?", companies) == ["AAPL"]
    assert detect_tickers("Microsofts revenue", companies) == ["MSFT"]
    names = {"META": "Meta Platforms, Inc.", "KO": "COCA COLA CO", "PEP": "PEPSICO INC"}
    assert detect_tickers("What legal proceedings does Meta mention?", names) == ["META"]
    assert detect_tickers("Coca-Cola or Pepsi revenue", names) == ["KO", "PEP"]


def test_detect_year() -> None:
    assert detect_year("Revenue in FY2022?") == 2022
    # the latest year: its filing also reports the earlier ones
    assert detect_year("revenue in 2019 and 2020") == 2020
    assert detect_year("FY2015 - FY2017 change in COGS") == 2017
    assert detect_year("liquidity for FY22?") == 2022
    assert detect_year("no year") is None


def test_detect_tickers_handles_edgar_names_and_aliases() -> None:
    companies = {
        "AMZN": "AMAZON COM INC",
        "GLW": "CORNING INC /NY",
        "COST": "COSTCO WHOLESALE CORP /NEW",
        "VZ": "VERIZON COMMUNICATIONS INC",
        "JNJ": "JOHNSON & JOHNSON",
        "AXP": "AMERICAN EXPRESS CO",
        "AWK": "AMERICAN WATER WORKS COMPANY, INC.",
    }
    assert detect_tickers("What is Amazon's FY2017 DPO?", companies) == ["AMZN"]
    assert detect_tickers("Corning working capital", companies) == ["GLW"]
    assert detect_tickers("Costco total assets", companies) == ["COST"]
    assert detect_tickers("Is Verizon capital intensive?", companies) == ["VZ"]
    assert detect_tickers("JnJ gross margin", companies) == ["JNJ"]
    assert detect_tickers("Does AMEX have an improving margin?", companies) == ["AXP"]
    # a generic first word ("american") must not match both AXP and AWK
    assert detect_tickers("American Water Works capex", companies) == ["AWK"]


def test_retriever_uses_detected_company(index: HybridIndex) -> None:
    passages = LibraryRetriever(index, min_similarity=0.0).retrieve("Microsoft Azure growth", None)
    assert passages and all(p.source.startswith("MSFT") for p in passages)


def test_retriever_falls_back_when_year_missing(index: HybridIndex) -> None:
    r = LibraryRetriever(index, min_similarity=0.0)
    assert r.retrieve("Apple iPhone sales in 2019", None)  # no 2019 filing: search all years
    assert r.retrieve("iPhone sales", Filters(ticker="AAPL", year=2019)) == []  # explicit filter


def test_retriever_uses_latest_filing_when_no_year_is_named(index: HybridIndex) -> None:
    r = LibraryRetriever(index, min_similarity=0.0)
    assert r.latest_year("MSFT") == 2023
    passages = r.retrieve("How fast did Microsoft Azure revenue grow?", None)
    assert passages and all(p.source.startswith("MSFT 10-K FY2023") for p in passages)
    # A named year still wins.
    passages = r.retrieve("How fast did Microsoft Azure revenue grow in 2022?", None)
    assert passages and passages[0].source.startswith("MSFT 10-K FY2022")


def test_retriever_needs_a_company(index: HybridIndex) -> None:
    # Without a company the passages would belong to an arbitrary filing.
    r = LibraryRetriever(index, min_similarity=0.0)
    assert r.retrieve("What was revenue in 2023?", None) == []
    assert r.retrieve("What was revenue in 2023?", Filters(ticker="AAPL"))


def test_retriever_threshold_returns_nothing_for_unrelated(index: HybridIndex) -> None:
    assert LibraryRetriever(index, min_similarity=0.9).retrieve("bake sourdough bread", None) == []


class ConstEmbedder:
    """Every text gets the same vector, so only BM25 decides the ranking."""

    name = "const"

    def embed_passages(self, texts: Sequence[str]) -> Vector:
        return np.full((len(texts), 4), 0.5, dtype=np.float32)

    def embed_query(self, text: str) -> Vector:
        return np.full(4, 0.5, dtype=np.float32)


def test_table_boost_prefers_statement_chunks() -> None:
    table = Chunk(
        "t", "AAPL", "Apple Inc.", 2023, "Item 8",
        "Purchases of property plant and equipment (10,959) (10,708) (11,085) "
        "Proceeds 1,234 2,345 3,456 Net cash used 22,354 22,165 14,545",
    )  # fmt: skip
    prose = Chunk(
        "p", "AAPL", "Apple Inc.", 2023, "Item 7",
        "We expect purchases of property plant and equipment, our capital expenditures, "
        "to support growth in data centers and retail stores.",
    )  # fmt: skip
    # other filings, so BM25 has realistic word statistics
    filler = [
        Chunk(f"f{i}", "KO", "Coca-Cola", 2023, "Item 1", f"beverage brands bottlers market {i}")
        for i in range(6)
    ]
    # ConstEmbedder: dense ranks by list order (table first), so BM25 decides any change
    idx = HybridIndex.build([table, prose, *filler], ConstEmbedder())
    question = "What was Apple's FY2023 capex?"
    keywords = expand_keywords(question)
    # "capex" appears in neither chunk, so keyword search without the glossary finds nothing
    assert not any(idx._bm25.get_scores(tokenize(question))[:2])  # type: ignore[union-attr]

    plain = idx.search(question, k=2, tickers=["AAPL"], keyword_query=keywords)
    boosted = idx.search(question, k=2, tickers=["AAPL"], keyword_query=keywords, table_boost=2.0)
    assert plain[0].score == plain[1].score  # prose wins keywords, table wins dense: a tie
    assert boosted[0].chunk.id == "t" and boosted[0].score > boosted[1].score


def test_expand_keywords_and_wants_figures() -> None:
    assert "purchases of property plant and equipment" in expand_keywords("FY2018 capex?")
    assert expand_keywords("Who is the CEO?") == "Who is the CEO?"
    # Plain-English "profit" finds the statement line "net income"; gross profit does not.
    assert expand_keywords("What was Walmart's profit in 2026?").startswith(
        "What was Walmart's profit in 2026? net income"
    )
    assert "net income" not in expand_keywords("What was the gross profit?")
    assert wants_figures("What is the quick ratio?")
    assert not wants_figures("Who are Boeing's primary customers?")


def test_retriever_search_skips_threshold_and_takes_k(index: HybridIndex) -> None:
    r = LibraryRetriever(index, k=1, min_similarity=0.9)
    assert len(r.search("bake sourdough bread", None)) == 1  # ranked even if unrelated
    assert len(r.search("revenue", None, k=3)) == 3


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
    if request.url.path == "/api/xbrl/companyfacts/CIK0000320193.json":
        return httpx.Response(200, json={"cik": 320193, "facts": {"us-gaap": {}}})
    return httpx.Response(404)


def test_edgar_finds_and_fetches_10k() -> None:
    http = httpx.Client(transport=httpx.MockTransport(edgar_handler), base_url="https://sec.gov")
    client = EdgarClient("Test test@example.com", client=http, min_interval_s=0)
    ref = client.find_10k("aapl")
    assert (ref.fiscal_year, ref.accession) == (2023, "0000320193-23-000106")
    assert ref.url.endswith("/320193/000032019323000106/aapl-20230930.htm")
    assert "10-K body" in client.fetch_html(ref)
    assert client.company_facts(ref.cik)["cik"] == 320193
    assert client.find_10k("AAPL", 2022).primary_document == "aapl-20220924.htm"
    with pytest.raises(EdgarError):
        client.find_10k("AAPL", 2010)
    with pytest.raises(EdgarError, match="Unknown ticker"):
        client.lookup("ZZZZ")


def test_edgar_requires_contact_user_agent() -> None:
    with pytest.raises(EdgarError):
        EdgarClient("")


class _ByWord:
    """Fake reranker: chunks containing the word score higher."""

    name = "fake"

    def __init__(self, word: str) -> None:
        self.word = word
        self.seen = 0

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.seen = len(texts)
        return [float(self.word in t.lower()) for t in texts]


def test_reranker_reorders_candidates_and_keeps_k(index: HybridIndex) -> None:
    question = "Apple iPhone net sales"
    plain = LibraryRetriever(index, k=1, min_similarity=0.0).search(question, None)
    assert plain[0].chunk.id == "a1"
    reranker = _ByWord("risk")  # prefers the other Apple chunk
    r = LibraryRetriever(
        index, k=1, min_similarity=0.0, reranker=reranker, candidates=5, rerank_mode="replace"
    )
    hits = r.search(question, None)
    assert reranker.seen > 1  # scored several candidates...
    assert [h.chunk.id for h in hits] == ["a2"]  # ...and kept the best k


def test_fused_reranking_keeps_a_strong_hybrid_hit(index: HybridIndex) -> None:
    question = "Apple iPhone net sales"
    plain = [
        h.chunk.id for h in LibraryRetriever(index, k=5, min_similarity=0.0).search(question, None)
    ]
    # The reranker puts the hybrid top hit last; fusion still keeps it above the rest
    # of the reranker's order because it was first in the hybrid order.
    reranker = _ByWord("risk")
    fused = LibraryRetriever(index, k=5, min_similarity=0.0, reranker=reranker, candidates=5)
    ids = [h.chunk.id for h in fused.search(question, None)]
    assert set(ids) == set(plain)
    assert ids.index("a1") < len(ids) - 1


def test_lower_case_ticker_is_detected_unless_it_is_a_word() -> None:
    companies = {"NFLX": "Netflix Inc", "COST": "COSTCO WHOLESALE CORP /NEW"}
    assert detect_tickers("nflx revenue in 2017", companies) == ["NFLX"]
    assert detect_tickers("what was the cost of sales?", companies) == []
    assert detect_tickers("COST revenue", companies) == ["COST"]


def test_three_letter_tickers_in_any_case_unless_a_word() -> None:
    companies = {"AWK": "American Water Works Company, Inc.", "CAT": "CATERPILLAR INC"}
    assert detect_tickers("aWk revenue from 2020 to 2023", companies) == ["AWK"]
    assert detect_tickers("awk reven from 2020 to 2022?", companies) == ["AWK"]
    assert detect_tickers("is a cat a good pet", companies) == []
    assert detect_tickers("CAT revenue 2023", companies) == ["CAT"]


def test_dense_weight_zero_ranks_by_keywords(index: HybridIndex) -> None:
    hits = index.search("Azure cloud revenue grew", k=4, dense_weight=0.0)
    assert hits and all("Azure" in h.chunk.text for h in hits[:2])


COMPANIES = {
    "COST": "COSTCO WHOLESALE CORP /NEW",
    "AWK": "American Water Works Company, Inc.",
    "JNJ": "JOHNSON & JOHNSON",
    "BBY": "BEST BUY CO INC",
    "T": "AT&T INC.",
}


@pytest.mark.parametrize(
    ("question", "ticker", "left"),
    [
        ("What was Costco's net income in 2021?", "COST", "What was net income in 2021?"),
        ("costcos cost of sales 2021", "COST", "cost of sales 2021"),  # "cost" is a word here
        ("COST cost of sales FY21", "COST", "cost of sales FY21"),
        ("AWK's capex", "AWK", "capex"),
        ("awk capex", "AWK", "capex"),
        ("how much did j&j spend on r&d", "JNJ", "how much did spend on r&d"),
        ("best buy total assets 2023", "BBY", "total assets 2023"),
        ("T net income 2024", "T", "net income 2024"),
    ],
)  # fmt: skip
def test_the_company_is_found_and_its_name_left_out(question: str, ticker: str, left: str) -> None:
    assert detect_tickers(question, COMPANIES) == [ticker]
    assert " ".join(without_names(question, [ticker], COMPANIES).split()) == left


def test_a_question_that_is_only_a_name_is_kept() -> None:
    assert without_names("Costco?", ["COST"], COMPANIES) == "Costco?"


@pytest.mark.parametrize(
    ("question", "words"),
    [
        ("how much did it spend on property and equipment", "purchases of property plant"),
        ("how much cash did it generate from operations", "provided by operating activities"),
        ("how much cash did it have at the end of 2022", "cash and cash equivalents"),
        ("how much did it spend on r&d", "research and development"),
        ("how much did it make in sales", "total net revenue"),
        ("what was its operating profit", "operating income"),
    ],
)
def test_everyday_phrases_become_the_reports_words(question: str, words: str) -> None:
    assert words in expand_keywords(question)
    assert wants_figures(question)


def test_the_two_kinds_of_cash_are_kept_apart() -> None:
    assert "cash equivalents" not in expand_keywords("cash generated by the business")
    assert "operating activities" not in expand_keywords("cash at year end")


@pytest.mark.parametrize(
    "question",
    [
        "What are the main risk factors?",
        "Who are the primary customers?",
        "Describe the legal proceedings",
        "What factories does it own?",
    ],
)
def test_questions_about_text_do_not_become_figure_questions(question: str) -> None:
    assert not wants_figures(question)
    assert expand_keywords(question).strip() == question


def test_a_line_item_brings_the_title_of_its_statement() -> None:
    assert "statements of operations" in expand_keywords("costco net income 2023")
    assert "balance sheets" in expand_keywords("costco total assets 2023")
    named = "Using the cash flow statement, how much revenue did Costco report?"
    assert "statements of operations" not in expand_keywords(named)


class SpyIndex:
    companies = COMPANIES

    def __init__(self) -> None:
        self.query = ""
        self.kwargs: dict[str, object] = {}

    def search(self, query: str, **kwargs: object) -> list[object]:
        self.query, self.kwargs = query, kwargs
        return []


def test_figure_questions_are_searched_by_keyword_alone() -> None:
    index = SpyIndex()
    retriever = LibraryRetriever(index)  # type: ignore[arg-type]
    retriever.search("Costco revenue in 2023", None)
    assert index.kwargs["dense_weight"] == 0.0
    retriever.search("What are Costco's main risks?", None)
    assert "dense_weight" not in index.kwargs  # about text: both rankings count


def test_only_the_keyword_search_loses_the_name() -> None:
    index = SpyIndex()
    retriever = LibraryRetriever(index)  # type: ignore[arg-type]
    retriever.search("Costco net income 2021", None)
    assert "Costco" in index.query  # the meaning-based search still reads the question
    assert "costco" not in str(index.kwargs["keyword_query"]).lower()
    assert index.kwargs["tickers"] == ["COST"]
