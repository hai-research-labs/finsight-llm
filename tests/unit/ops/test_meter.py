"""Every request leaves one row, under the right tenant, with its true cost."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import DecodingParams, FakeLLM, Generation
from finsight.ops.identity import COOKIE
from finsight.prompts import Message
from finsight.rag.index import HybridIndex
from finsight.rag.live import CompanyLoader, CompositeIndex
from finsight.service import NoRetriever
from tests.helpers import CHUNKS, HashEmbedder
from tests.unit.rag.test_live import FakeEdgar

ASK = {
    "question": "What were net sales in 2023?",
    "context": "Total net sales were $383,285 million in 2023.",
}


# The model times below are checked against half of the time the fake model waits:
# timers on Windows advance in steps of about 16 ms, so a wait can end early.


class Slow(FakeLLM):
    """Waits until released, so that a second request can join the run."""

    def __init__(self) -> None:
        super().__init__()
        self.started, self.release = threading.Event(), threading.Event()

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        self.started.set()
        assert self.release.wait(10)
        time.sleep(0.02)
        return super().generate(messages, params)


class SlowDown(FakeLLM):
    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        time.sleep(0.05)
        raise ConnectionError("model server down")


class Down(FakeLLM):
    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        raise ConnectionError("model server down")


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "state" / "finsight.db"


def app(db: Path, llm: FakeLLM | None = None, **settings: Any) -> FastAPI:
    return create_app(
        Settings(backend="fake", database_file=db, **settings),
        llm=llm or FakeLLM(),
        retriever=NoRetriever(),
    )


def rows(db: Path) -> list[dict[str, Any]]:
    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    out = [dict(r) for r in connection.execute("SELECT * FROM requests ORDER BY id")]
    connection.close()
    return out


def mcp_call(c: TestClient, tool: str, **arguments: Any) -> None:
    body = {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": tool, "arguments": arguments},
    }  # fmt: skip
    headers = {"Accept": "application/json, text/event-stream"}
    assert c.post("/mcp", json=body, headers=headers).status_code == 200


def test_one_browser_keeps_one_id_and_no_question_text_is_stored(db: Path) -> None:
    with TestClient(app(db)) as c:
        first = c.post("/ask", json=ASK)
        cookie = first.headers["set-cookie"].lower()
        assert "httponly" in cookie and "samesite=lax" in cookie
        again = c.post("/ask/stream", json=ASK)
        assert "set-cookie" not in again.headers
        assert c.get("/me").json()["requests"] == 2
    a, b = rows(db)
    assert a["tenant_id"] == b["tenant_id"] == a["user_id"]
    assert (a["outcome"], a["source"], b["source"]) == ("answered", "new", "stored")
    assert b["small_model_ms"] == 0
    assert a["small_model"] == "fake" and b["small_model"] is None
    assert "net sales" not in json.dumps([a, b]).lower()


def test_stream_sets_the_cookie_too(db: Path) -> None:
    with TestClient(app(db)) as c:
        assert COOKIE in c.post("/ask/stream", json=ASK).headers["set-cookie"]


def test_cookie_is_secure_over_https(db: Path) -> None:
    with TestClient(app(db), base_url="https://testserver") as c:
        assert "secure" in c.post("/ask", json=ASK).headers["set-cookie"].lower()


def test_other_browsers_cannot_read_or_delete(db: Path) -> None:
    application = app(db)
    with TestClient(application) as alice:
        alice.post("/ask", json=ASK)
        victim = rows(db)[0]["tenant_id"]
        bob = TestClient(application)
        for cookie in (None, victim, f"{victim}.{'0' * 64}"):
            bob.cookies.clear()
            if cookie:
                bob.cookies.set(COOKIE, cookie)
            assert bob.get("/me").json()["requests"] == 0
            assert bob.delete("/me").json() == {"deleted": 0}
        assert alice.get("/me").json()["requests"] == 1
        assert alice.delete("/me").json() == {"deleted": 1}
        assert alice.get("/me").json()["requests"] == 0


def test_simultaneous_identical_questions_are_two_rows_and_one_cost(db: Path) -> None:
    llm = Slow()
    application = app(db, llm)
    with TestClient(application) as a, ThreadPoolExecutor(2) as pool:
        b = TestClient(application)
        b.portal = a.portal  # same event loop, separate cookies
        one = pool.submit(a.post, "/ask", json=ASK)
        assert llm.started.wait(10)
        two = pool.submit(b.post, "/ask", json=ASK)
        time.sleep(0.2)
        llm.release.set()
        assert one.result(10).status_code == two.result(10).status_code == 200
    got = rows(db)
    assert sorted(r["source"] for r in got) == ["new", "shared"]
    assert len({r["tenant_id"] for r in got}) == 2
    assert len({r["run_id"] for r in got}) == 1
    cost = {r["source"]: r["small_model_ms"] for r in got}
    assert cost["new"] >= 10 and cost["shared"] == 0


def test_declined_failed_and_turned_away_requests_are_metered(db: Path) -> None:
    with TestClient(app(db, Down(), rate_limit_per_minute=2)) as c:
        c.post("/ask", json={"question": "Should I buy Apple stock?"})
        assert c.post("/ask", json=ASK).status_code == 503
        assert c.post("/ask", json=ASK).status_code == 429
    assert [(r["outcome"], r["reason"]) for r in rows(db)] == [
        ("declined", "investment_advice"),
        ("failed", None),
        ("rate_limited", None),
    ]


def test_a_failed_run_records_how_long_it_held_the_model(db: Path) -> None:
    with TestClient(app(db, SlowDown())) as c:
        assert c.post("/ask", json=ASK).status_code == 503
    [row] = rows(db)
    assert row["outcome"] == "failed" and row["small_model_ms"] >= 25


def test_a_timed_out_run_records_how_long_it_held_the_model(db: Path) -> None:
    llm = Slow()
    with TestClient(app(db, llm, request_timeout_s=0.1)) as c:
        assert c.post("/ask", json=ASK).status_code == 504
        llm.release.set()
    [row] = rows(db)
    assert row["outcome"] == "failed" and row["small_model_ms"] >= 50


def test_adding_a_company_is_metered(db: Path) -> None:
    application = app(db, company_loads_per_hour=1)
    with TestClient(application) as c:
        application.state.loader = CompanyLoader(
            CompositeIndex(HybridIndex.build(CHUNKS, HashEmbedder())), FakeEdgar
        )
        assert c.post("/companies", json={"ticker": "TSLA"}).status_code == 202
        assert c.post("/companies", json={"ticker": "NVDA"}).status_code == 429
        assert c.get("/me").json()["requests"] == 2
    assert [(r["action"], r["outcome"]) for r in rows(db)] == [
        ("add_company", "started"),
        ("add_company", "rate_limited"),
    ]


def test_an_mcp_search_that_fails_is_not_counted_as_answered(db: Path) -> None:
    class Broken(NoRetriever):
        def search(self, *_: object, **__: object) -> list[object]:
            raise ConnectionError("vector database down")

    application = create_app(
        Settings(backend="fake", database_file=db), llm=FakeLLM(), retriever=Broken()
    )
    with TestClient(application) as c:
        mcp_call(c, "search_filings", query="net sales")
    assert [(r["action"], r["outcome"]) for r in rows(db)] == [("search", "failed")]


def test_mcp_requests_have_their_own_tenant(db: Path) -> None:
    with TestClient(app(db)) as c:
        mcp_call(c, "ask_10k", question="What were Apple's net sales in 2023?")
        mcp_call(c, "search_filings", query="net sales")
        assert c.get("/me").json()["requests"] == 0
    got = rows(db)
    assert [(r["channel"], r["action"]) for r in got] == [("mcp", "question"), ("mcp", "search")]
    assert got[0]["tenant_id"] == got[1]["tenant_id"]
    assert got[0]["tenant_id"].startswith("mcp-") and "testclient" not in got[0]["tenant_id"]


def test_a_broken_database_does_not_break_answers(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_: object, **__: object) -> None:
        raise sqlite3.OperationalError("database or disk is full")

    monkeypatch.setattr("finsight.ops.storage.Store.add_request", full)
    with TestClient(app(db)) as c:
        assert c.post("/ask", json=ASK).status_code == 200
