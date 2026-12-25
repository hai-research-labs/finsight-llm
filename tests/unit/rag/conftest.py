"""A small index shared by the search tests."""

from __future__ import annotations

import pytest

from finsight.rag.index import HybridIndex
from tests.helpers import CHUNKS, HashEmbedder


@pytest.fixture
def index() -> HybridIndex:
    return HybridIndex.build(CHUNKS, HashEmbedder())
