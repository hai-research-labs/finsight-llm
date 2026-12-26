"""finsight.rag.index: the in-memory hybrid search."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from finsight.rag.index import Chunk, FastEmbedder, HybridIndex, Vector, tokenize
from finsight.rag.query import expand_keywords
from finsight.rag.retriever import make_reranker
from tests.helpers import CHUNKS, HashEmbedder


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


def test_dense_weight_zero_ranks_by_keywords(index: HybridIndex) -> None:
    hits = index.search("Azure cloud revenue grew", k=4, dense_weight=0.0)
    assert hits and all("Azure" in h.chunk.text for h in hits[:2])


def test_the_embedding_and_reranking_models_are_called_as_they_expect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Questions and passages take different calls: mixing them up lowers the search quietly."""

    class Embedding:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def passage_embed(self, texts: list[str]) -> list[list[float]]:
            return [[3.0, 4.0] for _ in texts]

        def query_embed(self, text: str) -> list[list[float]]:
            return [[0.0, 2.0]]

    class Cross:
        def __init__(self, model_name: str) -> None:
            pass

        def rerank(self, query: str, texts: list[str]) -> list[int]:
            return [len(t) for t in texts]

    monkeypatch.setattr("fastembed.TextEmbedding", Embedding)
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", Cross)
    embedder = FastEmbedder()
    assert embedder.name == "BAAI/bge-small-en-v1.5"
    np.testing.assert_allclose(embedder.embed_passages(["a", "b"]), [[0.6, 0.8]] * 2)
    np.testing.assert_allclose(embedder.embed_query("a"), [0.0, 1.0])
    assert make_reranker(None) is None
    reranker = make_reranker("any")
    assert reranker is not None and reranker.score("q", ["a", "abc"]) == [1.0, 3.0]
