"""The app as it starts on the server, with stand-ins only at its edges: the SEC's site, the
language model's text and the embedding model. Everything between them is the real code."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import FakeLLM
from finsight.prompts import Message
from finsight.rag import index as index_module
from finsight.rag import store as store_module
from finsight.rag.index import Chunk, HybridIndex
from tests.helpers import HashEmbedder
from tests.integration.sec_site import FIGURES, SecSite

SALES = FIGURES["AAPL"]["Revenues"]
PASSAGES = [
    Chunk(
        "a1",
        "AAPL",
        "Apple Inc.",
        2023,
        "Item 7. MD&A",
        f"Total net sales were ${SALES[2023]:,} million in fiscal 2023 and "
        f"${SALES[2022]:,} million in fiscal 2022.",
    ),
    Chunk(
        "b1",
        "BA",
        "BOEING CO",
        2022,
        "Item 7. MD&A",
        "Total net sales were $66,608 million in fiscal 2022.",
    ),
    Chunk("a2", "AAPL", "Apple Inc.", 2023, "Item 1A. Risk Factors", "Supply chain risk in Asia."),
]


def read_the_passage(messages: Sequence[Message]) -> str:
    """What a careful model does: the figure of the asked year, from the source that has it."""
    prompt = messages[-1]["content"]
    asked = prompt.lower().rsplit("question", 1)[-1]
    if not re.search("sales|total revenue", asked):
        return "Insufficient verified data in the provided sources."
    year = next(iter(re.findall(r"20\d\d", asked)), "2023")
    for number, text in re.findall(r"\[Source (\d+)\]\n(.*?)(?=\n\n|\Z)", prompt, re.DOTALL):
        if m := re.search(rf"sales were [^.]*?\$([\d,]+)\s+million in\s+fiscal {year}", text):
            return f"Total net sales, {year}: ${m[1]} million [Source {number}]"
    return "Insufficient verified data in the provided sources."


@pytest.fixture
def sec(monkeypatch: pytest.MonkeyPatch) -> SecSite:
    site = SecSite()
    client = httpx.Client
    monkeypatch.setattr(
        "finsight.sec.edgar.httpx.Client",
        lambda **kw: client(transport=httpx.MockTransport(site), **kw),
    )
    return site


@pytest.fixture(params=["memory", "qdrant"])
def settings(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Settings:
    """The server's settings, once with the passages in memory and once in Qdrant."""
    HybridIndex.build(PASSAGES, HashEmbedder()).save(tmp_path / "index")
    monkeypatch.setattr(index_module, "FastEmbedder", HashEmbedder)
    database = store_module.connect(":memory:")  # outlives a restart of the app, as on the server
    monkeypatch.setattr(store_module, "connect", lambda url: database)
    return Settings(
        backend="fake",
        answer_format="show_work",
        library_dir=tmp_path / "index",
        qdrant_url="http://qdrant:6333" if request.param == "qdrant" else "",
        min_similarity=0.0,
        sec_edgar_user_agent="finWren tests tests@example.com",
        rate_limit_per_minute=1000,
        company_loads_per_hour=100,
        database_file=tmp_path / "state" / "finsight.db",
        metrics_file=tmp_path / "state" / "metrics.json",
    )


Start = Callable[..., TestClient]


@pytest.fixture
def start(settings: Settings, sec: SecSite) -> Iterator[Start]:
    """Starts the app; a second call starts it again with the same files."""
    running: list[TestClient] = []

    def stop() -> None:
        while running:
            running.pop().__exit__(None, None, None)

    def begin(reply: Callable[[Sequence[Message]], str] = read_the_passage) -> TestClient:
        stop()
        client = TestClient(create_app(settings, llm=FakeLLM(reply)))
        running.append(client.__enter__())
        return client

    yield begin
    stop()
