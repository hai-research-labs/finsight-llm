"""finsight.rag.live: adding a company by ticker while the app runs."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import FakeLLM
from finsight.rag.index import HybridIndex
from finsight.rag.live import CompanyLoader, CompositeIndex, LoaderBusy, _limit
from finsight.rag.retriever import LibraryRetriever
from finsight.schemas import AskRequest
from finsight.sec.edgar import EdgarError, FilingRef
from finsight.service import AnswerService, library_contents
from tests.helpers import CHUNKS, HashEmbedder

TSLA = FilingRef(
    "TSLA", "Tesla, Inc.", 1318605, "0001628280-26-000001", "tsla.htm", "2025-12-31", 2025
)
TSLA_HTML = """<html><body>
<p>Item 1. Business</p><p>Tesla designs and sells electric vehicles and energy storage.</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Total revenues were $97,690 million in 2025 compared to $96,773 million in 2024.</p>
<p>Item 8. Financial Statements</p>
<p>Total revenues | 97,690 | 96,773 | 81,462</p>
</body></html>"""


class FakeEdgar:
    def __init__(self, fail: str | None = None, missing_years: tuple[int, ...] = ()) -> None:
        self.fail = fail
        self.missing_years = missing_years
        self.fetched = 0
        self.asked: list[int | None] = []

    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
        self.asked.append(fiscal_year)
        if self.fail:
            raise EdgarError(self.fail)
        if fiscal_year is None:
            return TSLA
        if fiscal_year in self.missing_years:
            raise EdgarError(f"no 10-K for fiscal {fiscal_year}")
        return dataclasses.replace(TSLA, accession=f"x-{fiscal_year}", fiscal_year=fiscal_year)

    def fetch_html(self, ref: FilingRef) -> str:
        self.fetched += 1
        return TSLA_HTML


def make(edgar: FakeEdgar | None = None, **kw: int) -> tuple[CompositeIndex, CompanyLoader]:
    composite = CompositeIndex(HybridIndex.build(CHUNKS, HashEmbedder()))
    fake = edgar or FakeEdgar()
    return composite, CompanyLoader(composite, lambda: fake, **kw)


def test_added_company_is_searchable_next_to_the_library() -> None:
    composite, loader = make()
    status = loader.run_now("tsla")
    assert status.state == "ready" and status.company == "Tesla, Inc." and status.chunks > 0
    assert composite.companies["TSLA"] == "Tesla, Inc."
    assert "AAPL" in composite.companies  # the library is still there

    retriever = LibraryRetriever(composite, min_similarity=0.0)  # type: ignore[arg-type]
    passages = retriever.retrieve("What were Tesla's total revenues in 2025?", None)
    assert passages and all(p.source.startswith("TSLA 10-K FY2025") for p in passages)
    assert any("97,690" in p.text for p in passages)
    # Library companies are still answered from the library.
    apple = retriever.retrieve("Apple iPhone net sales 2023", None)
    assert apple and apple[0].source.startswith("AAPL")


def test_answer_service_answers_about_an_added_company() -> None:
    composite, loader = make()
    loader.run_now("TSLA")
    service = AnswerService(
        llm=FakeLLM("Total revenues were $97,690 million in 2025. [Source 1]"),
        retriever=LibraryRetriever(composite, min_similarity=0.0),  # type: ignore[arg-type]
    )
    out = service.answer(AskRequest(question="What were Tesla's total revenues in 2025?"))
    assert not out.refused, out


def test_library_company_with_latest_year_is_not_downloaded() -> None:
    class Latest(FakeEdgar):
        def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
            return FilingRef("AAPL", "Apple Inc.", 320193, "x", "a.htm", "2023-09-30", 2023)

    edgar = Latest()
    composite, loader = make(edgar)
    status = loader.run_now("AAPL")
    assert status.state == "ready" and status.message.startswith("Already loaded")
    assert edgar.fetched == 0 and not composite.has_added("AAPL")
    assert not loader.would_start("AAPL")  # a repeat does not ask the SEC again


def test_library_company_gets_its_newer_filing() -> None:
    class Newer(FakeEdgar):
        def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
            return FilingRef("MSFT", "MICROSOFT CORP", 789019, "y", "m.htm", "2025-06-30", 2025)

    composite, loader = make(Newer())
    status = loader.run_now("MSFT")
    assert status.state == "ready" and status.fiscal_year == 2025 and status.chunks > 0
    # Both the library years (2022, 2023) and the added year are searchable.
    years = {h.chunk.fiscal_year for h in composite.search("revenue", k=10, tickers=["MSFT"])}
    assert {2025, 2023} <= years


@pytest.mark.parametrize(
    ("error", "message"),
    [
        ("Unknown ticker: ZZZZ", "No US listed company"),
        ("No 10-K found for X (fiscal year None)", "no annual report"),
        ("GET https://sec.gov -> HTTP 503", "could not be reached"),
    ],
)
def test_failures_are_reported_in_plain_words(error: str, message: str) -> None:
    _, loader = make(FakeEdgar(fail=error))
    status = loader.run_now("ZZZZ")
    assert status.state == "failed" and message in status.message
    # A failed ticker can be retried.
    assert loader.run_now("ZZZZ").state == "failed"


def test_second_share_class_reuses_the_loaded_filing() -> None:
    # GOOG and GOOGL are one company with one 10-K: the second is not downloaded again.
    edgar = FakeEdgar()
    composite, loader = make(edgar)
    loader.run_now("TSLA")
    status = loader.run_now("TSLB")
    assert status.state == "ready" and "Already loaded as TSLA" in status.message
    assert edgar.fetched == 1 and "TSLB" not in composite.companies


def test_chosen_year_is_added_next_to_the_latest() -> None:
    edgar = FakeEdgar()
    composite, loader = make(edgar)
    loader.run_now("TSLA")
    status = loader.run_now("tsla", 2022)
    assert status.state == "ready" and status.fiscal_year == 2022 and status.chunks > 0
    assert edgar.asked == [None, 2022]
    # One entry in the company list, with both years.
    retriever = LibraryRetriever(composite, min_similarity=0.0)  # type: ignore[arg-type]
    tesla = [c for c in library_contents(retriever) if c["ticker"] == "TSLA"]
    assert tesla == [{"ticker": "TSLA", "company": "Tesla, Inc.", "fiscal_years": [2022, 2025]}]
    # A question about 2022 is answered from the 2022 report.
    passages = retriever.retrieve("What were Tesla's total revenues in 2022?", None)
    assert passages and all("FY2022" in p.source for p in passages)
    # Asking again costs nothing.
    assert not loader.would_start("TSLA", 2022)


def test_chosen_year_falls_back_to_the_next_filing_year() -> None:
    # Retailers' fiscal 2022 ends in January 2023 and can be filed as 2023.
    edgar = FakeEdgar(missing_years=(2022,))
    _, loader = make(edgar)
    status = loader.run_now("TSLA", 2022)
    assert status.state == "ready" and status.fiscal_year == 2023
    assert edgar.asked == [2022, 2023]


def test_one_load_at_a_time() -> None:
    _, loader = make()
    loader._busy.acquire()
    with pytest.raises(LoaderBusy):
        loader.request("TSLA")
    loader._busy.release()


def test_oldest_added_company_is_dropped_at_the_limit() -> None:
    composite, loader = make(max_companies=1)
    loader.run_now("TSLA")
    other = HybridIndex.build(
        [CHUNKS[0].__class__("n1", "NKE", "NIKE, Inc.", 2025, "Item 7. MD&A", "Nike revenue")],
        HashEmbedder(),
    )
    composite.add("NKE", other, max_companies=1)
    assert "TSLA" not in composite.companies and "NKE" in composite.companies
    assert loader.would_start("TSLA")  # dropped, so it can be loaded again


def test_long_filings_keep_statements_first() -> None:
    from finsight.rag.index import Chunk

    chunks = [Chunk(f"x{i}", "JPM", "JPM", 2025, "Item 1. Business", "x") for i in range(10)]
    chunks.append(Chunk("s", "JPM", "JPM", 2025, "Item 8. Financial Statements", "table"))
    kept = _limit(chunks, 3)
    assert len(kept) == 3 and kept[-1].id == "s"


# --------------------------------------------------------------------------- #
# API
# --------------------------------------------------------------------------- #


@pytest.fixture
def client() -> Iterator[TestClient]:
    composite, loader = make()
    settings = Settings(backend="fake", company_loads_per_hour=2)
    retriever = LibraryRetriever(composite, min_similarity=0.0)  # type: ignore[arg-type]
    app = create_app(settings, llm=FakeLLM(), retriever=retriever)
    with TestClient(app) as c:
        app.state.loader = loader
        yield c


def test_api_add_company_then_poll_until_ready(client: TestClient) -> None:
    assert client.get("/companies").json() == {"enabled": True}
    r = client.post("/companies", json={"ticker": "tsla"})
    assert r.status_code == 202
    for _ in range(50):
        status = client.get("/companies/TSLA").json()
        if status["state"] in ("ready", "failed"):
            break
        time.sleep(0.05)
    assert status["state"] == "ready" and status["fiscal_year"] == 2025
    assert any(c["ticker"] == "TSLA" for c in client.get("/library").json())


def test_api_add_a_chosen_year(client: TestClient) -> None:
    r = client.post("/companies", json={"ticker": "TSLA", "fiscal_year": 2022})
    assert r.status_code == 202
    for _ in range(50):
        status = client.get("/companies/TSLA", params={"fiscal_year": 2022}).json()
        if status["state"] in ("ready", "failed"):
            break
        time.sleep(0.05)
    assert status["state"] == "ready" and status["fiscal_year"] == 2022
    years = {c["ticker"]: c["fiscal_years"] for c in client.get("/library").json()}
    assert 2022 in years["TSLA"]
    assert (
        client.post("/companies", json={"ticker": "TSLA", "fiscal_year": 1990}).status_code == 422
    )


def test_api_rejects_bad_tickers_and_limits_loads(client: TestClient) -> None:
    assert client.post("/companies", json={"ticker": "rm -rf"}).status_code == 422
    assert client.get("/companies/NOPE").status_code == 404
    codes = [client.post("/companies", json={"ticker": t}).status_code for t in "ABC"]
    assert codes[-1] == 429


def test_api_feature_off_without_user_agent() -> None:
    app = create_app(Settings(backend="fake"), llm=FakeLLM())
    with TestClient(app) as c:
        assert c.get("/companies").json() == {"enabled": False}
        assert c.post("/companies", json={"ticker": "TSLA"}).status_code == 503


def test_a_fault_while_loading_is_told_and_can_be_tried_again() -> None:
    class Broken(FakeEdgar):
        def fetch_html(self, ref: FilingRef) -> str:
            self.fetched += 1
            if self.fetched == 1:
                raise RuntimeError("connection reset")
            return "" if self.fetched == 2 else TSLA_HTML

    composite, loader = make(Broken())
    first = loader.run_now("TSLA")
    assert (first.state, first.message) == ("failed", "Loading failed. Please try again later.")
    assert loader.run_now("TSLA").state == "failed"  # a report without text
    assert "TSLA" not in composite.companies
    assert loader.run_now("TSLA").state == "ready"  # nothing stays locked


def test_the_report_of_one_year_is_named_and_an_already_loaded_one_is_not_read_again() -> None:
    edgar = FakeEdgar()
    composite, loader = make(edgar)
    assert loader.status("TSLA") is None
    assert loader.run_now("TSLA", 2024).fiscal_year == 2024
    assert loader.run_now("TSLA", 2024).state == "ready" and edgar.fetched == 1
    assert composite.catalog()["TSLA"] == ("Tesla, Inc.", {2024})
    done: list[str] = []
    loader.request("TSLA", 2024, on_done=lambda s: done.append(s.state))
    assert done == ["ready"]


def test_only_one_company_is_loaded_at_a_time() -> None:
    _, loader = make()
    loader._busy.acquire()
    with pytest.raises(LoaderBusy):
        loader.run_now("TSLA")
    with pytest.raises(LoaderBusy):
        loader.request("TSLA")
    loader._busy.release()
    assert loader.run_now("TSLA").state == "ready"
