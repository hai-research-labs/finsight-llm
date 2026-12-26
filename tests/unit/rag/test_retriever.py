"""finsight.rag.retriever: which filings and passages a question gets."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from finsight.rag.index import Chunk, HybridIndex
from finsight.rag.retriever import LibraryRetriever, detect_tickers, detect_year, without_names
from finsight.schemas import Filters
from tests.helpers import HashEmbedder


def test_a_brand_names_its_company_when_no_company_is_named() -> None:
    companies = {"AMZN": "AMAZON COM INC", "AAPL": "Apple Inc."}
    assert detect_tickers("What was AWS revenue in 2024?", companies) == ["AMZN"]
    assert detect_tickers("iPhone sales 2025", companies) == ["AAPL"]
    assert detect_tickers("Does Apple use AWS?", companies) == ["AAPL"]
    assert detect_tickers("paws and claws revenue", companies) == []
    assert detect_tickers("iPhone sales 2025", {"MSFT": "MICROSOFT CORP"}) == []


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
    water = {"AWK": "American Water Works Company, Inc.", "AXP": "AMERICAN EXPRESS CO"}
    assert detect_tickers("american waters net income in 2022", water) == ["AWK"]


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


def test_a_missing_year_is_read_from_the_next_report() -> None:
    def report(year: int) -> Chunk:
        text = f"Nike annual report {year}: revenues, fiscal {year}, fiscal {year - 1}"
        return Chunk(f"nke-{year}", "NKE", "NIKE, Inc.", year, "Item 8. Financial Statements", text)

    held = HybridIndex.build([report(y) for y in (2018, 2019, 2021, 2023)], HashEmbedder())
    r = LibraryRetriever(held, min_similarity=0.0)

    def years(question: str) -> set[int]:
        return {h.chunk.fiscal_year for h in r.search(question, None)}

    # FY2018 and FY2019 cannot hold a figure for 2022, whatever words the question shares.
    assert years("Nike revenue in fiscal 2022") == years("Nike revenue 2022") == {2023}
    assert years("Nike revenue in fiscal 2021") == {2021}  # its own report comes first
    assert years("Nike revenue in fiscal 2017") == {2018}
    assert years("Nike revenue in fiscal 2016") == {2018}  # two years later: still shown
    # No report can show 2015 or 2025: every year is searched, as before.
    assert years("Nike revenue in fiscal 2015") == {2018, 2019, 2021, 2023}
    assert years("Nike revenue in fiscal 2025") == {2018, 2019, 2021, 2023}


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


def test_retriever_search_skips_threshold_and_takes_k(index: HybridIndex) -> None:
    r = LibraryRetriever(index, k=1, min_similarity=0.9)
    assert len(r.search("bake sourdough bread", None)) == 1  # ranked even if unrelated
    assert len(r.search("revenue", None, k=3)) == 3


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
        # The full name, as the company list on the page writes it.
        ("What was Best Buy Co Inc's revenue?", "BBY", "What was revenue?"),
        ("American Water Works Company, Inc.'s revenue", "AWK", "revenue"),
    ],
)  # fmt: skip
def test_the_company_is_found_and_its_name_left_out(question: str, ticker: str, left: str) -> None:
    assert detect_tickers(question, COMPANIES) == [ticker]
    assert " ".join(without_names(question, [ticker], COMPANIES).split()) == left


def test_a_question_that_is_only_a_name_is_kept() -> None:
    assert without_names("Costco?", ["COST"], COMPANIES) == "Costco?"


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
