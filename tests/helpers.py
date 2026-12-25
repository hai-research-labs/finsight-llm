"""A deterministic embedder and a few passages, shared by several tests."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from finsight.rag.index import Chunk, Vector, tokenize


# A deterministic embedder: bag of hashed words. Similar words -> similar vectors,
# good enough to test ranking logic without downloading a model.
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
