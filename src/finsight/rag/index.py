"""A small hybrid search index: dense (bge-small) + BM25, fused with RRF.

Why not a vector database: the demo library is about 20 filings, roughly
10-20k chunks. Exact cosine search over a numpy matrix takes milliseconds at
that size, needs no extra service, and ships inside the container as two
files. A vector DB (Chroma, pgvector) is the next step past ~1M chunks.

Why hybrid: dense search finds paraphrases ("sales" ~ "revenue"); BM25 finds
exact terms that 10-K questions often contain (tickers, "Item 7A", "EBITDA",
specific numbers). Reciprocal Rank Fusion merges the two rankings without
having to calibrate their scores against each other.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from rank_bm25 import BM25Okapi

from finsight.rag.query import numeric_density

Vector = NDArray[np.float32]


@dataclass(frozen=True)
class Chunk:
    id: str
    ticker: str
    company: str
    fiscal_year: int
    section: str  # "Item 7. Management's Discussion and Analysis"
    text: str

    @property
    def label(self) -> str:
        return f"{self.ticker} 10-K FY{self.fiscal_year}, {self.section}"


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    dense: float  # cosine similarity, used for the relevance threshold
    score: float  # fused RRF score, used for ranking


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> Vector: ...

    def embed_query(self, text: str) -> Vector: ...


class FastEmbedder:
    """bge-small-en-v1.5 through ONNX Runtime: CPU-only, no torch, ~130 MB."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed_passages(self, texts: Sequence[str]) -> Vector:
        return _normalize(np.array(list(self._model.passage_embed(list(texts))), dtype=np.float32))

    def embed_query(self, text: str) -> Vector:
        matrix = _normalize(np.array(list(self._model.query_embed(text)), dtype=np.float32))
        row: Vector = matrix[0]
        return row


def _normalize(m: Vector) -> Vector:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return (m / np.maximum(norms, 1e-12)).astype(np.float32)


_TOKEN = re.compile(r"[a-z0-9][a-z0-9\.\-%$]*")


def tokenize(text: str) -> list[str]:
    return [t.rstrip(".") for t in _TOKEN.findall(text.lower())]


class HybridIndex:
    def __init__(self, chunks: Sequence[Chunk], embeddings: Vector, embedder: Embedder) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings differ in length")
        self.chunks = list(chunks)
        self.embeddings = embeddings
        self.embedder = embedder
        self._bm25 = BM25Okapi([tokenize(c.text) for c in self.chunks]) if self.chunks else None
        self._tickers = np.array([c.ticker for c in self.chunks])
        self._density = np.array([numeric_density(c.text) for c in self.chunks], dtype=np.float32)
        self._years = np.array([c.fiscal_year for c in self.chunks])

    # ---- build / persist -------------------------------------------------------

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embedder: Embedder, batch: int = 64) -> HybridIndex:
        parts = [
            embedder.embed_passages([c.text for c in chunks[i : i + batch]])
            for i in range(0, len(chunks), batch)
        ]
        dim = parts[0].shape[1] if parts else 0
        emb = np.vstack(parts) if parts else np.zeros((0, dim), dtype=np.float32)
        return cls(chunks, emb, embedder)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        with (directory / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")
        meta = {"embedder": self.embedder.name, "chunks": len(self.chunks)}
        (directory / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    @classmethod
    def load(cls, directory: Path, embedder: Embedder) -> HybridIndex:
        meta = json.loads((directory / "meta.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(f"index built with {meta['embedder']}, not {embedder.name}")
        with (directory / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        embeddings = np.load(directory / "embeddings.npy").astype(np.float32)
        return cls(chunks, embeddings, embedder)

    # ---- query -------------------------------------------------------------------

    @property
    def companies(self) -> dict[str, str]:
        """ticker -> company name, for detecting companies in questions."""
        return {c.ticker: c.company for c in self.chunks}

    def _mask(self, tickers: Iterable[str] | None, year: int | None) -> NDArray[np.bool_]:
        mask = np.ones(len(self.chunks), dtype=bool)
        if tickers:
            mask &= np.isin(self._tickers, [t.upper() for t in tickers])
        if year is not None:
            mask &= self._years == year
        return mask

    def search(
        self,
        query: str,
        k: int = 4,
        tickers: Iterable[str] | None = None,
        year: int | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
        keyword_query: str | None = None,
        table_boost: float = 0.0,
        dense_weight: float = 1.0,
    ) -> list[Hit]:
        """Hybrid search. `keyword_query` (default: the query) feeds BM25 only, so vocabulary
        expansion cannot blur the dense embedding. `table_boost` > 0 scales BM25 scores up
        for number-dense chunks (financial statements), for questions that want figures.
        `dense_weight` scales the dense ranking's share of the fusion (1.0: equal)."""
        if not self.chunks:
            return []
        mask = self._mask(tickers, year)
        if not mask.any():
            return []
        allowed = np.flatnonzero(mask)

        dense = self.embeddings[allowed] @ self.embedder.embed_query(query)
        dense_order = allowed[np.argsort(-dense)[:candidates]]
        dense_by_idx = dict(zip(allowed.tolist(), dense.tolist(), strict=True))

        assert self._bm25 is not None
        words = tokenize(keyword_query or query)
        bm25 = np.asarray(self._bm25.get_batch_scores(words, allowed.tolist()))
        if table_boost:
            # density is capped at 0.5 numbers per word, so a full table gets 1 + table_boost
            bm25 = bm25 * (1 + table_boost * np.minimum(self._density[allowed], 0.5) / 0.5)
        bm25_order = [int(allowed[i]) for i in np.argsort(-bm25)[:candidates] if bm25[i] > 0]

        fused: dict[int, float] = {}
        for weight, ranking in ((dense_weight, dense_order.tolist()), (1.0, bm25_order)):
            for rank, idx in enumerate(ranking, start=1):
                fused[idx] = fused.get(idx, 0.0) + weight / (rrf_k + rank)

        top = sorted(fused, key=lambda i: fused[i], reverse=True)[:k]
        return [Hit(self.chunks[i], dense_by_idx[i], fused[i]) for i in top]
