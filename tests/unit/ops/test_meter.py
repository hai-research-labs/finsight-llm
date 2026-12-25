"""Every request leaves one row, under the right tenant, with its true cost."""

from __future__ import annotations

import json
import random
import socket
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import DecodingParams, FakeLLM, Generation
from finsight.ops.identity import COOKIE, Tenant
from finsight.ops.meter import Meter
from finsight.ops.storage import Store
from finsight.prompts import Message
from finsight.rag.index import HybridIndex
from finsight.rag.live import CompanyLoader, CompositeIndex
from finsight.schemas import AskResponse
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


class SlowSearch(NoRetriever):
    """Fails after a while for a question that says so; no model has run by then."""

    def retrieve(self, question: str, filters: Any) -> list[Any]:
        if "search down" in question:
            time.sleep(0.1)
            raise ConnectionError("vector database down")
        return super().retrieve(question, filters)


@pytest.fixture
def failing_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """The answer checks crash on a text that says so: after the model has answered."""
    from finsight import service

    verify = service._verify

    def checks(text: str, sources: Sequence[str]) -> Any:
        if "break the checks" in text:
            raise RuntimeError("a fault in the checks")
        return verify(text, sources)

    monkeypatch.setattr(service, "_verify", checks)


def app(db: Path, llm: FakeLLM | None = None, **settings: Any) -> FastAPI:
    return create_app(
        Settings(backend="fake", database_file=db, **settings),
        llm=llm or FakeLLM(),
        retriever=SlowSearch(),
    )


def rows(db: Path) -> list[dict[str, Any]]:
    connection = sqlite3.connect(db)
    connection.row_factory = sqlite3.Row
    out = [dict(r) for r in connection.execute("SELECT * FROM requests ORDER BY id")]
    connection.close()
    return out


def wait_for(ready: Callable[[], bool], seconds: float = 10) -> None:
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end
        time.sleep(0.02)


def mcp_call(c: TestClient | httpx.Client, tool: str, **arguments: Any) -> None:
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


def test_a_run_given_up_on_is_charged_until_the_model_stops(db: Path) -> None:
    llm = Slow()
    with TestClient(app(db, llm, request_timeout_s=0.1)) as c:
        assert c.post("/ask", json=ASK).status_code == 504
        [row] = rows(db)
        assert row["outcome"] == "failed" and row["small_model"] == "fake"
        before = row["small_model_ms"]
        time.sleep(0.3)
        llm.release.set()
        wait_for(lambda: rows(db)[0]["small_model_ms"] >= before + 150)
    assert len(rows(db)) == 1


@pytest.mark.usefixtures("failing_checks")
def test_a_run_that_fails_after_the_model_keeps_its_tokens(db: Path) -> None:
    llm = Counting(1)
    with TestClient(app(db, llm)) as c:
        body = {**ASK, "context": ASK["context"] + " break the checks"}
        assert c.post("/ask", json=body).status_code == 503
    [row] = rows(db)
    assert row["outcome"] == "failed" and row["small_model"] == "fake"
    assert row["small_prompt_tokens"] == llm.tokens_in > 0
    assert row["small_output_tokens"] == llm.tokens_out > 0


def test_a_failed_search_is_not_charged_as_model_time(db: Path) -> None:
    with TestClient(app(db)) as c:
        body = {"question": "What were net sales in 2023? search down"}
        assert c.post("/ask", json=body).status_code == 503
    [row] = rows(db)
    assert row["outcome"] == "failed" and row["total_ms"] >= 50
    assert (row["small_model"], row["small_model_ms"]) == (None, 0)


def test_a_model_without_token_counts_is_reported(
    db: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with TestClient(app(db)) as c:
        assert c.post("/ask", json=ASK).status_code == 200
    assert "no token counts" in caplog.text


def test_a_row_that_could_not_be_written_is_written_later(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(*_: object, **__: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    store = Store(db)
    meter = Meter(store, "r", 400)
    first = meter.start(Tenant("a", "a"), "web")
    with monkeypatch.context() as broken:
        broken.setattr(store, "add_request", locked)
        broken.setattr(store, "update_request", locked)
        first.ended("failed", "new")
        second = meter.start(Tenant("b", "b"), "web")
        second.ended("busy")
        assert [r["outcome"] for r in rows(db)] == ["running"]
    time.sleep(0.05)
    meter.start(Tenant("c", "c"), "web").ended("busy")
    got = rows(db)
    assert [(r["tenant_id"], r["outcome"]) for r in got] == [
        ("a", "failed"),
        ("b", "busy"),
        ("c", "busy"),
    ]
    assert got[2]["at"] - got[1]["at"] >= 0.02  # the time of arrival, not of writing


def test_a_deleted_id_does_not_come_back_with_a_row_that_waited(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked(*_: object, **__: object) -> None:
        raise sqlite3.OperationalError("database is locked")

    store = Store(db)
    meter = Meter(store, "r", 400)
    visitor = Tenant("a", "a")
    answer = AskResponse(
        answer="x",
        citations=[],
        refused=False,
        reason=None,
        model="fake",
        request_id="run",
        latency_ms=1,
    )
    written = meter.start(visitor, "web")
    with monkeypatch.context() as broken:
        broken.setattr(store, "add_request", locked)
        broken.setattr(store, "update_request", locked)
        written.answered(answer)
        meter.start(visitor, "web").answered(answer)
        running = meter.start(visitor, "web")
        meter.start(Tenant("b", "b"), "web").ended("busy")
        assert meter.forget(visitor) == 3
    running.answered(answer)
    got = rows(db)
    assert sorted(r["tenant_id"] for r in got) == ["b", "deleted", "deleted", "deleted"]
    assert not any(r["run_id"] for r in got) and "a" not in {r["user_id"] for r in got}
    assert all(r["outcome"] != "running" for r in got)


def test_visitors_do_not_wait_for_a_locked_database(db: Path) -> None:
    with TestClient(app(db)) as c:
        other = sqlite3.connect(db, isolation_level=None)
        other.execute("BEGIN IMMEDIATE")
        began = time.monotonic()
        assert c.post("/ask", json=ASK).status_code == 200
        assert time.monotonic() - began < 2
        other.execute("COMMIT")
        other.close()
    assert [r["outcome"] for r in rows(db)] == ["answered"]


def test_our_own_release_check_is_kept_apart_from_visitors(db: Path) -> None:
    with TestClient(app(db)) as c:
        c.post("/ask", json=ASK, headers={"X-Release-Check": "1"})
        c.post("/ask", json=ASK)
    assert [r["channel"] for r in rows(db)] == ["check", "web"]


def test_a_request_cut_off_by_a_restart_is_still_counted(db: Path) -> None:
    Meter(Store(db), "old", 400).start(Tenant("a", "a"), "web")  # the process ends here
    assert [r["outcome"] for r in rows(db)] == ["running"]
    app(db)
    assert [r["outcome"] for r in rows(db)] == ["interrupted"]


def test_deleting_my_data_also_covers_the_question_being_answered(db: Path) -> None:
    llm = Slow()
    with TestClient(app(db, llm)) as c, ThreadPoolExecutor(1) as pool:
        c.get("/me")
        first = c.post("/ask", json={"question": "Should I buy Apple stock?"})
        assert first.status_code == 200
        running = pool.submit(c.post, "/ask", json=ASK)
        assert llm.started.wait(10)
        assert c.delete("/me").json() == {"deleted": 2}
        llm.release.set()
        assert running.result(10).status_code == 200
    got = rows(db)
    assert {(r["tenant_id"], r["user_id"], r["run_id"]) for r in got} == {
        ("deleted", "deleted", None)
    }
    assert got[1]["outcome"] == "answered" and got[1]["small_model_ms"] > 0


def test_old_rows_are_deleted_while_the_server_runs(
    db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = Store(db)
    meter = Meter(store, "r", keep_days=30)
    meter.start(Tenant("a", "a"), "web").ended("busy")
    later = time.time() + 31 * 86_400
    monkeypatch.setattr("time.time", lambda: later)
    meter.start(Tenant("b", "b"), "web").ended("busy")
    assert [r["tenant_id"] for r in rows(db)] == ["b"]


class Counting(FakeLLM):
    """Keeps its own account of what it did, to compare the meter with."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.random = random.Random(seed)
        self.ms, self.tokens_in, self.tokens_out = 0.0, 0, 0

    def generate(self, messages: Sequence[Message], params: DecodingParams) -> Generation:
        question = messages[-1]["content"]
        began = time.perf_counter()
        time.sleep(0.4 if "slowly" in question else 0.01)
        self.ms += (time.perf_counter() - began) * 1000
        if "crash" in question:
            raise ConnectionError("model server down")
        used = self.random.randint(100, 3000), self.random.randint(5, 200)
        self.tokens_in += used[0]
        self.tokens_out += used[1]
        answer = super().generate(messages, params)
        return Generation(answer.text, self.name, *used)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.usefixtures("failing_checks")
def test_the_meter_agrees_with_an_independent_count(db: Path, seed: int) -> None:
    """Five visitors and some MCP clients send a random mix, six at a time: new, repeated and
    shared questions, declined ones, visitors who leave early, timeouts, and faults before, in
    and after the model."""
    llm = Counting(seed)
    application = app(
        db, llm, request_timeout_s=0.2, rate_limit_per_minute=10_000, max_queued_requests=5
    )
    port = socket.socket()
    port.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(application, log_level="critical"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [port]})
    thread.start()
    wait_for(lambda: server.started)
    url = f"http://127.0.0.1:{port.getsockname()[1]}"
    visitors = [httpx.Client(base_url=url, timeout=20) for _ in range(5)]
    sent = Counter[int]()
    kinds = ("new", "new", "repeat", "repeat", "leave", "advice", "mcp")
    faults = ("crash", "slowly", "search down", "break the checks")
    plan = [(n, llm.random.randrange(5), llm.random.choice(kinds + faults)) for n in range(150)]

    def send(step: tuple[int, int, str]) -> None:
        number, who, kind = step
        client = visitors[who]
        which = number // 6 if kind == "repeat" else number
        question = f"What were net sales in 2023? {kind} {which}"
        if kind == "advice":
            question = "Should I buy Apple stock?"
        if kind == "mcp":
            mcp_call(client, "ask_10k", question=question)
        elif kind == "leave":
            with client.stream("POST", "/ask/stream", json={**ASK, "question": question}) as r:
                next(r.iter_lines())
        elif kind == "search down":
            client.post("/ask", json={"question": question})
        else:  # the model repeats the pasted text, so this one reaches the checks
            context = f"{ASK['context']} {kind if kind == 'break the checks' else ''}"
            client.post("/ask", json={"question": question, "context": context})

    try:
        for who, client in enumerate(visitors):  # gives each visitor a cookie
            client.post("/ask", json={"question": "Should I buy Apple stock?"})
            sent[who] += 1
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(send, plan))
        sent.update(who for _, who, kind in plan if kind != "mcp")
        wait_for(lambda: all(r["outcome"] != "running" for r in rows(db)))
        time.sleep(0.5)  # the last run given up on
        for who, client in enumerate(visitors):
            assert client.get("/me").json()["requests"] == sent[who]
    finally:
        server.should_exit = True
        thread.join(10)
        for client in visitors:
            client.close()

    got = rows(db)
    assert len(got) == len(plan) + 5  # one row for each request, whatever happened to it
    assert sum(r["small_prompt_tokens"] for r in got) == llm.tokens_in > 0
    assert sum(r["small_output_tokens"] for r in got) == llm.tokens_out
    metered = sum(r["small_model_ms"] for r in got)
    assert metered == pytest.approx(llm.ms, rel=0.05, abs=150)
    for r in got:  # only the request that started a run carries its cost
        if r["source"] != "new":
            assert r["small_model_ms"] == r["small_prompt_tokens"] == 0
        assert (r["small_model"] is not None) or r["small_model_ms"] == 0


def test_adding_a_company_is_metered(db: Path) -> None:
    application = app(db, company_loads_per_hour=1)
    with TestClient(application) as c:
        application.state.loader = CompanyLoader(
            CompositeIndex(HybridIndex.build(CHUNKS, HashEmbedder())), FakeEdgar
        )
        assert c.post("/companies", json={"ticker": "TSLA"}).status_code == 202
        assert c.post("/companies", json={"ticker": "NVDA"}).status_code == 429
        assert c.get("/me").json()["requests"] == 2
        wait_for(lambda: rows(db)[0]["outcome"] != "running")
    assert [(r["action"], r["outcome"]) for r in rows(db)] == [
        ("add_company", "answered"),
        ("add_company", "rate_limited"),
    ]


def test_a_company_that_cannot_be_added_is_metered_as_failed(db: Path) -> None:
    application = app(db)
    with TestClient(application) as c:
        application.state.loader = CompanyLoader(
            CompositeIndex(HybridIndex.build(CHUNKS, HashEmbedder())),
            lambda: FakeEdgar(fail="no 10-K found"),
        )
        assert c.post("/companies", json={"ticker": "TSLA"}).status_code == 202
        wait_for(lambda: rows(db)[0]["outcome"] != "running")
    assert [(r["action"], r["outcome"]) for r in rows(db)] == [("add_company", "failed")]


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
