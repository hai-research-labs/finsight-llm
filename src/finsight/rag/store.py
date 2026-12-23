"""10-K passages in Qdrant: the built library and companies added by visitors,
kept in one persistent collection.

Each passage is one Qdrant point with two vectors and a payload:
- "dense": the bge-small embedding (384 numbers, cosine similarity), which
  matches by meaning ("sales" finds "revenue");
- "bm25": a sparse keyword vector. Qdrant multiplies each term's weight by its
  inverse document frequency (IDF), so rare terms such as "EBITDA" count more;
- payload: ticker, company, fiscal year, section, text, plus where the passage
  came from ("library" or "added") so a library rebuild never deletes what
  visitors added.

Search runs the dense and the keyword query in one request, then fuses the two
rankings with Reciprocal Rank Fusion here, exactly as the in-memory HybridIndex
does (including the table boost for figure questions), so results stay
comparable between the two stores.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
import warnings
import zlib
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient, models

from finsight.rag.index import Chunk, Embedder, Hit, HybridIndex, Vector, tokenize
from finsight.rag.query import numeric_density

log = logging.getLogger(__name__)

DENSE = "dense"
SPARSE = "bm25"
# BM25 term-frequency saturation and length normalisation (the rank_bm25 defaults).
K1, B = 1.5, 0.75
AVG_WORDS = 300.0  # passages are packed to about 300 words
_NAMESPACE = uuid.UUID("6f1c3c56-1d3a-4b8e-9a39-6a3f1f0e7c11")
_PAYLOAD_INDEXES = {
    "ticker": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "origin": models.PayloadSchemaType.KEYWORD,
    "load_key": models.PayloadSchemaType.KEYWORD,
    "company_lc": models.PayloadSchemaType.KEYWORD,
    "library_rev": models.PayloadSchemaType.KEYWORD,
}


def term_id(term: str) -> int:
    """A stable number for a word: sparse vectors are indexed by integers."""
    return zlib.crc32(term.encode("utf-8"))


def bm25_document(text: str) -> models.SparseVector:
    """BM25 term weights of a passage, without IDF (Qdrant applies it)."""
    terms = tokenize(text)
    counts = Counter(term_id(t) for t in terms)
    norm = K1 * (1 - B + B * len(terms) / AVG_WORDS)
    ids = sorted(counts)
    return models.SparseVector(
        indices=ids, values=[counts[i] * (K1 + 1) / (counts[i] + norm) for i in ids]
    )


def bm25_query(text: str) -> models.SparseVector:
    ids = sorted({term_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def connect(url: str) -> QdrantClient:
    """ "http://qdrant:6333" for a server, ":memory:" for tests, or a folder path
    for Qdrant's embedded mode (no server, data on disk)."""
    if url == ":memory:":
        return QdrantClient(location=":memory:")
    if not url.startswith(("http://", "https://")):
        return QdrantClient(path=url)
    client = QdrantClient(url=url, timeout=30)
    # In Compose the app can start before the Qdrant container accepts connections.
    for attempt in range(30):
        try:
            client.get_collections()
            return client
        except Exception:
            if attempt == 29:
                raise
            log.info("waiting for Qdrant at %s", url)
            time.sleep(2)
    return client


class QdrantIndex:
    """Same interface as CompositeIndex (search, companies, add, holder, ...),
    so the retriever and the company loader work with either store."""

    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self._lock = threading.Lock()
        self._ensure_collection()
        # ticker -> company, and (ticker, origin) -> years, for listing and detection.
        self._names: dict[str, str] = {}
        self._years: dict[tuple[str, str], set[int]] = {}
        self._added: dict[str, float] = {}  # load_key -> added_at, oldest first
        self._refresh_catalog()

    # ---- collection ----------------------------------------------------------

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        dim = len(self.embedder.embed_query("dimension probe"))
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():  # embedded mode ignores payload indexes, and says so
            warnings.simplefilter("ignore", UserWarning)
            for field, schema in _PAYLOAD_INDEXES.items():
                self.client.create_payload_index(self.collection, field, field_schema=schema)
        log.info("created Qdrant collection %s (%d dimensions)", self.collection, dim)

    def _refresh_catalog(self) -> None:
        names: dict[str, str] = {}
        years: dict[tuple[str, str], set[int]] = {}
        added: dict[str, float] = {}
        offset: Any = None
        while True:
            points, offset = self.client.scroll(
                self.collection,
                limit=2000,
                offset=offset,
                with_payload=["ticker", "company", "fiscal_year", "origin", "load_key", "added_at"],
                with_vectors=False,
            )
            for p in points:
                pl = p.payload or {}
                names.setdefault(pl["ticker"], pl["company"])
                years.setdefault((pl["ticker"], pl["origin"]), set()).add(int(pl["fiscal_year"]))
                if pl["origin"] == "added":
                    added[pl["load_key"]] = float(pl.get("added_at", 0.0))
            if offset is None:
                break
        self._names, self._years = names, years
        self._added = dict(sorted(added.items(), key=lambda kv: kv[1]))

    def count(self, origin: str | None = None) -> int:
        flt = _filter(origin=origin) if origin else None
        return self.client.count(self.collection, count_filter=flt, exact=True).count

    # ---- writing ---------------------------------------------------------------

    def upsert(
        self,
        chunks: Sequence[Chunk],
        embeddings: Vector,
        origin: str,
        load_key: str = "",
        library_rev: str = "",
        batch: int = 256,
    ) -> None:
        now = time.time()
        for start in range(0, len(chunks), batch):
            points = [
                models.PointStruct(
                    id=point_id(f"{origin}:{c.id}"),
                    vector={
                        DENSE: embeddings[start + i].tolist(),
                        SPARSE: bm25_document(c.text),
                    },
                    payload={
                        "chunk_id": c.id,
                        "ticker": c.ticker,
                        "company": c.company,
                        "company_lc": c.company.lower(),
                        "fiscal_year": c.fiscal_year,
                        "section": c.section,
                        "text": c.text,
                        "density": numeric_density(c.text),
                        "origin": origin,
                        "load_key": load_key,
                        "library_rev": library_rev,
                        "added_at": now,
                    },
                )
                for i, c in enumerate(chunks[start : start + batch])
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    def sync_library(self, directory: Path) -> str:
        """Make the collection's library passages equal the built index files in
        `directory` (chunks.jsonl, embeddings.npy, meta.json), reusing their
        embeddings. Passages added by visitors are kept. Returns the revision."""
        meta_bytes = (directory / "meta.json").read_bytes()
        meta = json.loads(meta_bytes)
        if meta["embedder"] != self.embedder.name:
            raise ValueError(f"index built with {meta['embedder']}, not {self.embedder.name}")
        chunks_path = directory / "chunks.jsonl"
        rev = f"{zlib.crc32(meta_bytes + chunks_path.read_bytes()):08x}"
        current = self.client.count(
            self.collection, count_filter=_filter(origin="library", library_rev=rev), exact=True
        ).count
        if current and current == self.count("library") == meta["chunks"]:
            log.info("Qdrant library is current (rev %s, %d passages)", rev, current)
            return rev
        start = time.perf_counter()
        with chunks_path.open(encoding="utf-8") as f:
            chunks = [Chunk(**json.loads(line)) for line in f if line.strip()]
        embeddings = np.load(directory / "embeddings.npy").astype(np.float32)
        self.client.delete(
            self.collection, points_selector=models.FilterSelector(filter=_filter(origin="library"))
        )
        self.upsert(chunks, embeddings, origin="library", library_rev=rev)
        self._refresh_catalog()
        log.info(
            "Qdrant library loaded: rev %s, %d passages in %.0f s",
            rev,
            len(chunks),
            time.perf_counter() - start,
        )
        return rev

    def add(self, key: str, index: HybridIndex, max_companies: int) -> None:
        """Store a filing a visitor loaded (embeddings already computed). Beyond
        `max_companies` added filings, the oldest is deleted."""
        with self._lock:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(filter=_filter(load_key=key)),
            )
            self.upsert(index.chunks, index.embeddings, origin="added", load_key=key)
            self._added.pop(key, None)
            self._added[key] = time.time()
            while len(self._added) > max_companies:
                oldest = next(iter(self._added))
                self.client.delete(
                    self.collection,
                    points_selector=models.FilterSelector(filter=_filter(load_key=oldest)),
                )
                del self._added[oldest]
                log.info("dropped added filing %s (limit %d)", oldest, max_companies)
            self._refresh_catalog()

    # ---- the CompositeIndex interface -----------------------------------------

    def has_added(self, key: str) -> bool:
        return key in self._added

    def added_keys(self) -> list[str]:
        return list(self._added)

    def holder(self, company: str, fiscal_year: int) -> str | None:
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=_filter(company_lc=company.lower(), fiscal_year=fiscal_year),
            limit=1,
            with_payload=["ticker"],
            with_vectors=False,
        )
        return str(points[0].payload["ticker"]) if points and points[0].payload else None

    def base_years(self, ticker: str) -> set[int]:
        return set(self._years.get((ticker, "library"), set()))

    def library_company(self, ticker: str) -> str | None:
        return self._names[ticker] if (ticker, "library") in self._years else None

    def catalog(self) -> dict[str, tuple[str, set[int]]]:
        out: dict[str, tuple[str, set[int]]] = {}
        for (ticker, _), years in self._years.items():
            name, have = out.get(ticker, (self._names[ticker], set()))
            out[ticker] = (name, have | years)
        return out

    @property
    def companies(self) -> dict[str, str]:
        return dict(self._names)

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
        flt = _filter(ticker=[t.upper() for t in tickers] if tickers else None, fiscal_year=year)
        dense_q, sparse_q = self.embedder.embed_query(query), bm25_query(keyword_query or query)
        requests = [
            models.QueryRequest(
                query=dense_q.tolist(), using=DENSE, filter=flt, limit=candidates, with_payload=True
            )
        ]
        if sparse_q.indices:
            # More keyword candidates than needed: the table boost can reorder them.
            limit = candidates * 3 if table_boost else candidates
            requests.append(
                models.QueryRequest(
                    query=sparse_q, using=SPARSE, filter=flt, limit=limit, with_payload=True
                )
            )
        results = self.client.query_batch_points(self.collection, requests=requests)
        dense_hits = results[0].points
        sparse_hits = sorted(
            results[1].points if len(results) > 1 else [],
            key=lambda p: -p.score * _boost(p.payload, table_boost),
        )[:candidates]
        chunks: dict[str, Chunk] = {}
        dense_score: dict[str, float] = {}
        fused: dict[str, float] = {}
        for p in dense_hits:
            dense_score[str(p.id)] = p.score
        for weight, ranking in ((dense_weight, dense_hits), (1.0, sparse_hits)):
            for rank, p in enumerate(ranking, start=1):
                pid = str(p.id)
                chunks[pid] = _chunk(p.payload)
                fused[pid] = fused.get(pid, 0.0) + weight / (rrf_k + rank)
        top = sorted(fused, key=lambda i: fused[i], reverse=True)[:k]
        missing = [pid for pid in top if pid not in dense_score]
        if missing:  # keyword-only hits still need their cosine for the relevance threshold
            vectors = self.client.retrieve(self.collection, ids=missing, with_vectors=[DENSE])
            for rec in vectors:
                vec = rec.vector.get(DENSE) if isinstance(rec.vector, dict) else None
                dense_score[str(rec.id)] = float(np.dot(np.asarray(vec), dense_q)) if vec else 0.0
        return [Hit(chunks[pid], dense_score.get(pid, 0.0), fused[pid]) for pid in top]


def _boost(payload: dict[str, Any] | None, table_boost: float) -> float:
    if not table_boost or not payload:
        return 1.0
    return 1 + table_boost * min(float(payload.get("density", 0.0)), 0.5) / 0.5


def _chunk(payload: dict[str, Any] | None) -> Chunk:
    pl = payload or {}
    return Chunk(
        id=pl["chunk_id"],
        ticker=pl["ticker"],
        company=pl["company"],
        fiscal_year=int(pl["fiscal_year"]),
        section=pl["section"],
        text=pl["text"],
    )


def _filter(**conditions: object) -> models.Filter:
    must: list[models.Condition] = []
    for field, value in conditions.items():
        if value is None:
            continue
        if isinstance(value, list):
            must.append(models.FieldCondition(key=field, match=models.MatchAny(any=value)))
        else:
            must.append(models.FieldCondition(key=field, match=models.MatchValue(value=value)))  # type: ignore[arg-type]
    return models.Filter(must=must)
