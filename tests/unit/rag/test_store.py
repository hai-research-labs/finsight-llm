"""Qdrant store, in Qdrant's in-memory mode (no server): the same search
behaviour as the in-memory index, plus persistence of added filings."""

from __future__ import annotations

from pathlib import Path

import pytest

from finsight.rag import store as store_module
from finsight.rag.index import HybridIndex
from finsight.rag.live import CompanyLoader
from finsight.rag.retriever import LibraryRetriever
from finsight.rag.store import QdrantIndex, bm25_document, bm25_query, connect
from finsight.service import library_contents
from tests.helpers import CHUNKS, HashEmbedder
from tests.unit.rag.test_live import TSLA, FakeEdgar


@pytest.fixture
def library(tmp_path: Path) -> Path:
    HybridIndex.build(CHUNKS, HashEmbedder()).save(tmp_path / "index")
    return tmp_path / "index"


def make(library: Path, client: object = None) -> QdrantIndex:
    store = QdrantIndex(client or connect(":memory:"), "filings", HashEmbedder())  # type: ignore[arg-type]
    store.sync_library(library)
    return store


def test_library_sync_is_idempotent_and_keeps_added_filings(library: Path) -> None:
    store = make(library)
    assert store.count("library") == len(CHUNKS)
    rev = store.sync_library(library)  # unchanged files: nothing is rewritten
    assert store.sync_library(library) == rev and store.count("library") == len(CHUNKS)

    loader = CompanyLoader(store, FakeEdgar)
    assert loader.run_now("TSLA").state == "ready"
    added = store.count("added")
    assert added > 0
    # A rebuilt library replaces library passages only.
    store.sync_library(library)
    assert store.count("added") == added


def test_search_matches_the_in_memory_index(library: Path) -> None:
    store = make(library)
    memory = HybridIndex.build(CHUNKS, HashEmbedder())
    for question in ("What were Apple's net sales?", "Microsoft cloud revenue", "risk factors"):
        q = [h.chunk.id for h in store.search(question, k=3)]
        m = [h.chunk.id for h in memory.search(question, k=3)]
        assert q[0] == m[0], question  # same best passage
    hits = store.search("revenue", k=10, tickers=["AAPL"], year=2023)
    assert hits and all(h.chunk.ticker == "AAPL" and h.chunk.fiscal_year == 2023 for h in hits)


def test_added_filing_survives_a_restart(library: Path, tmp_path: Path) -> None:
    path = str(tmp_path / "qdrant")
    store = make(library, connect(path))
    CompanyLoader(store, FakeEdgar).run_now("TSLA", 2022)
    store.client.close()

    # A new process: same folder, nothing in memory.
    again = make(library, connect(path))
    loader = CompanyLoader(again, FakeEdgar)
    assert again.has_added("TSLA@2022")
    assert not loader.would_start("TSLA", 2022)  # not downloaded again
    status = loader.status("TSLA", 2022)
    assert status is not None and status.state == "ready"
    retriever = LibraryRetriever(again, min_similarity=0.0)  # type: ignore[arg-type]
    tesla = [c for c in library_contents(retriever) if c["ticker"] == "TSLA"]
    assert tesla and tesla[0]["fiscal_years"] == [2022]
    passages = retriever.retrieve("What were Tesla's total revenues in 2022?", None)
    assert passages and all(p.source.startswith("TSLA 10-K FY2022") for p in passages)
    again.client.close()


def test_oldest_added_filing_is_dropped_at_the_limit(library: Path) -> None:
    store = make(library)
    loader = CompanyLoader(store, FakeEdgar, max_companies=1)
    loader.run_now("TSLA", 2021)
    loader.run_now("TSLA", 2022)
    assert store.added_keys() == ["TSLA@2022"]
    assert store.base_years("TSLA") == set()  # added filings are not "library"


def test_share_class_is_found_in_qdrant(library: Path) -> None:
    store = make(library)
    CompanyLoader(store, FakeEdgar).run_now("TSLA")
    assert store.holder("TESLA, INC.", TSLA.fiscal_year) == "TSLA"
    assert store.holder("Tesla, Inc.", 1999) is None


def test_bm25_vectors() -> None:
    doc = bm25_document("revenue revenue growth")
    assert len(doc.indices) == 2 and max(doc.values) > min(doc.values)  # repeated term weighs more
    assert bm25_query("revenue growth").values == [1.0, 1.0]


def test_the_app_waits_for_a_database_that_starts_later(monkeypatch: pytest.MonkeyPatch) -> None:
    """In Docker the app can be up before Qdrant; after a minute it gives up with the reason."""
    waits: list[float] = []

    class Starting:
        ready_after = 3

        def __init__(self, **kwargs: object) -> None:
            self.calls = 0

        def get_collections(self) -> None:
            self.calls += 1
            if self.calls <= self.ready_after:
                raise ConnectionError("refused")

    monkeypatch.setattr(store_module, "QdrantClient", Starting)
    monkeypatch.setattr("finsight.rag.store.time.sleep", waits.append)
    connect("http://qdrant:6333")
    assert len(waits) == 3
    Starting.ready_after = 1000
    with pytest.raises(ConnectionError):
        connect("http://qdrant:6333")


def test_a_folder_keeps_the_passages_on_disk(library: Path, tmp_path: Path) -> None:
    client = connect(str(tmp_path / "qdrant"))
    make(library, client)
    client.close()
    again = QdrantIndex(connect(str(tmp_path / "qdrant")), "filings", HashEmbedder())
    assert again.count("library") == len(CHUNKS)
    again.client.close()


def test_a_library_made_with_another_embedding_model_is_refused(library: Path) -> None:
    class Other(HashEmbedder):
        name = "another-model"

    store = QdrantIndex(connect(":memory:"), "filings", Other())
    with pytest.raises(ValueError, match="another-model"):
        store.sync_library(library)
