"""FastAPI app: chat page at /, JSON API at /ask (and /ask/stream with progress
steps), health at /health.

uv run uvicorn finsight.api:create_app --factory --reload   # local, Ollama by default
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse

from finsight import __version__
from finsight.brand import product_id, render
from finsight.config import Settings, get_settings
from finsight.llm import LLM, DecodingParams, build_llm
from finsight.ops import identity
from finsight.ops.identity import Identity, Tenant, load_secret
from finsight.ops.limits import GenerationGate, RateLimiter
from finsight.ops.meter import Entry, Meter, MeteredLLM
from finsight.ops.metrics import Metrics
from finsight.ops.storage import Store
from finsight.schemas import AddCompanyRequest, AskRequest, AskResponse
from finsight.service import (
    AnswerService,
    NoRetriever,
    Retriever,
    StepCallback,
    library_contents,
)

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

    from finsight.rag.live import CompanyLoader
    from finsight.rag.store import QdrantIndex
    from finsight.sec.parts import PartsLookup
    from finsight.sec.series import SeriesLookup

log = logging.getLogger("finsight")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
    ),
}


def build_retriever(settings: Settings) -> Retriever:
    """The 10-K library if it has been built (scripts/build_library.py), else none."""
    if not (settings.library_dir / "meta.json").exists():
        log.warning("no 10-K library at %s: pasted context only", settings.library_dir)
        return NoRetriever()
    from finsight.rag.index import FastEmbedder, HybridIndex
    from finsight.rag.live import CompositeIndex
    from finsight.rag.retriever import LibraryRetriever, make_reranker

    index: CompositeIndex | QdrantIndex
    if settings.qdrant_url:
        from finsight.rag.store import QdrantIndex, connect

        index = QdrantIndex(
            connect(settings.qdrant_url), settings.qdrant_collection, FastEmbedder()
        )
        index.sync_library(settings.library_dir)
        log.info(
            "10-K passages in Qdrant: %d library, %d added",
            index.count("library"),
            index.count("added"),
        )
    else:
        base = HybridIndex.load(settings.library_dir, FastEmbedder())
        log.info("10-K library loaded: %d chunks", len(base.chunks))
        # Companies added at run time by ticker are searched next to the built library.
        index = CompositeIndex(base)
    reranker = make_reranker(settings.rerank_model)
    if reranker:
        log.info("reranker: %s over %d candidates", reranker.name, settings.rerank_candidates)
    return LibraryRetriever(
        index,  # type: ignore[arg-type]
        k=settings.retrieval_k,
        min_similarity=settings.min_similarity,
        reranker=reranker,
        candidates=settings.rerank_candidates,
        rerank_mode=settings.rerank_mode,
    )


def build_loader(settings: Settings, retriever: Retriever) -> CompanyLoader | None:
    """Live company loading needs the built library and an SEC User-Agent."""
    from finsight.rag.live import CompanyLoader, CompositeIndex
    from finsight.rag.store import QdrantIndex

    index = getattr(retriever, "index", None)
    if not settings.sec_edgar_user_agent or not isinstance(index, CompositeIndex | QdrantIndex):
        log.info("adding companies by ticker: off")
        return None
    if "@" not in settings.sec_edgar_user_agent:
        # SEC rejects anonymous clients; say so at startup instead of failing every load.
        log.warning("adding companies by ticker: off (SEC_EDGAR_USER_AGENT needs an email)")
        return None
    from finsight.sec.edgar import EdgarClient

    user_agent = settings.sec_edgar_user_agent
    return CompanyLoader(
        index, lambda: EdgarClient(user_agent), max_companies=settings.max_added_companies
    )


def build_series(settings: Settings, retriever: Retriever) -> SeriesLookup | None:
    """Multi-year questions from SEC XBRL data; needs an SEC User-Agent with an email."""
    if "@" not in settings.sec_edgar_user_agent:
        log.info("multi-year answers from SEC figures: off")
        return None
    from finsight.sec.edgar import EdgarClient
    from finsight.sec.series import SeriesLookup

    user_agent = settings.sec_edgar_user_agent

    def companies() -> dict[str, str]:
        return {str(c["ticker"]): str(c["company"]) for c in library_contents(retriever)}

    def years() -> dict[str, set[int]]:
        return {
            str(c["ticker"]): {int(y) for y in c["fiscal_years"]}  # type: ignore[attr-defined]
            for c in library_contents(retriever)
        }

    return SeriesLookup(lambda: EdgarClient(user_agent), companies, years=years)


def build_parts(settings: Settings) -> PartsLookup | None:
    """Figures of segments, products and regions from the tags of the reports."""
    if "@" not in settings.sec_edgar_user_agent:
        return None
    from finsight.sec.edgar import EdgarClient
    from finsight.sec.parts import PartsLookup

    database = settings.database_file
    directory = database.with_name("parts") if database else None
    return PartsLookup(lambda: EdgarClient(settings.sec_edgar_user_agent), directory)


def build_service(
    settings: Settings, llm: LLM | None = None, retriever: Retriever | None = None
) -> AnswerService:
    """The answering service with everything the settings switch on. The web app and the local
    MCP server both use it, so that they give the same answers."""
    retriever = retriever or build_retriever(settings)
    service = AnswerService(
        llm=llm or build_llm(settings),
        params=DecodingParams.from_settings(settings),
        retriever=retriever,
        answer_format=settings.answer_format,
        cache_size=settings.answer_cache_size,
    )
    service.series = build_series(settings, retriever)
    service.parts = build_parts(settings)
    service.xbrl_check = settings.xbrl_check
    return service


def disk_used_pct(path: str = "/") -> int:
    """Used share of the disk holding the container's files, in percent.

    With Docker's overlay storage this is the server's root disk, which filled up once
    and stopped a release; .github/workflows/watch.yml alerts when it passes 85%."""
    usage = shutil.disk_usage(path)
    return round(100 * usage.used / usage.total) if usage.total else 0


class RunFailed(HTTPException):
    """A run that ended without an answer. `late` is the work itself when it is still
    going on after a timeout."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        late: asyncio.Task[AskResponse] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail)
        self.late = late


def disk_report(path: Path | None) -> dict[str, Any] | None:
    """What uses the disk, as last measured on the server; None if it was not."""
    if path is None:
        return None
    try:
        report = json.loads(path.read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return report if isinstance(report, dict) else None


def create_app(
    settings: Settings | None = None,
    llm: LLM | None = None,
    retriever: Retriever | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    if settings.otel_endpoint:
        from finsight.ops.tracing import setup_otel

        setup_otel(settings.otel_endpoint, version=__version__)

    mcp_server: MCPServer | None = None  # set below when /mcp is served

    async def save_meter_rows() -> None:
        """Write rows that had to wait for the database, also when no new request comes."""
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(meter.save_waiting)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the model and the index once, at startup.
        model = llm or build_llm(settings)
        app.state.service = build_service(settings, MeteredLLM(model), retriever)
        log.info("model ready: %s", model.name)
        app.state.loader = build_loader(settings, app.state.service.retriever)
        saver = asyncio.create_task(save_meter_rows())
        try:
            if mcp_server is None:
                yield
            else:
                async with mcp_server.session_manager.run():
                    yield
        finally:
            saver.cancel()
            meter.save_waiting()

    app = FastAPI(
        title=settings.product_name,
        version=__version__,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )
    limiter = RateLimiter(settings.rate_limit_per_minute)
    load_limiter = RateLimiter(settings.company_loads_per_hour, window_s=3600)
    gate = GenerationGate(settings.max_concurrent_generations, settings.max_queued_requests)
    metrics = Metrics(state_file=settings.metrics_file)
    db_file = settings.database_file
    store = Store(db_file)
    meter = Meter(store, release=settings.git_sha, keep_days=settings.usage_retention_days)
    ids = Identity(load_secret(db_file.with_name("identity.key") if db_file else None))
    static = files("finsight").joinpath("static")
    pages = {
        name: render(static.joinpath(name).read_text(encoding="utf-8"), settings)
        for name in (
            "index.html",
            "how.html",
            "story.html",
            "connect.html",
            "status.html",
            "site.css",
        )
    }

    @app.middleware("http")
    async def security_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        response.headers.update(SECURITY_HEADERS)
        return response

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return pages["index.html"]

    # Information pages, and the addresses they had before, so old links still work.
    info_pages = {
        "/architecture": "how.html",
        "/development": "story.html",
        "/integrations": "connect.html",
        "/performance": "status.html",
    }
    old_paths = {
        "/how-it-works": "/architecture",
        "/story": "/development",
        "/connect": "/integrations",
        "/use-from-claude": "/integrations",
        "/status": "/performance",
    }

    def page(name: str) -> Callable[[], HTMLResponse]:
        return lambda: HTMLResponse(pages[name])

    def moved(target: str) -> Callable[[], RedirectResponse]:
        return lambda: RedirectResponse(target, status_code=301)

    for path, name in info_pages.items():
        app.add_api_route(path, page(name), methods=["GET"], include_in_schema=False)
    for old, target in old_paths.items():
        app.add_api_route(old, moved(target), methods=["GET"], include_in_schema=False)

    @app.get("/stats")
    def stats() -> dict[str, object]:
        """Outcomes and latencies of the questions this server has received
        (finsight.ops.metrics). Shown on the status page; holds no question text."""
        return metrics.summary()

    @app.get("/site.css", include_in_schema=False)
    def stylesheet() -> Response:
        return Response(pages["site.css"], media_type="text/css")

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        service: AnswerService = request.app.state.service
        return {
            "status": "ok",
            "model": service.llm.name,
            "version": __version__,
            "commit": settings.git_sha,
            "disk_used_pct": disk_used_pct(),
            "disk_report": disk_report(settings.disk_report_file),
        }

    @app.get("/library")
    def library(request: Request) -> list[dict[str, object]]:
        """Companies and fiscal years available for questions without pasted context."""
        service: AnswerService = request.app.state.service
        return library_contents(service.retriever)

    # Identical questions being answered right now share one answer: a visitor who
    # leaves the page and comes back, or two visitors asking the same thing,
    # wait for the running answer instead of queueing a second one.
    inflight: dict[str, asyncio.Task[AskResponse]] = {}

    def visitor(request: Request, response: Response) -> Tenant:
        """The visitor's tenant from the signed cookie, or a new one, set on `response`."""
        tenant = ids.from_cookie(request.cookies.get(identity.COOKIE))
        if tenant is None:
            tenant = ids.new()
            response.set_cookie(
                identity.COOKIE,
                ids.to_cookie(tenant),
                max_age=identity.COOKIE_MAX_AGE_S,
                httponly=True,
                secure=request.url.scheme == "https",
                samesite="lax",
            )
        return tenant

    def meter_run(entry: Entry, task: asyncio.Task[AskResponse], shared: bool) -> None:
        """Write the entry when the run ends, also if the visitor has left by then."""

        def done(t: asyncio.Task[AskResponse]) -> None:
            error = None if t.cancelled() else t.exception()
            if t.cancelled() or error is not None:
                entry.ended("failed", "shared" if shared else "new")
                if not shared and isinstance(error, RunFailed) and error.late is not None:
                    # The model still works on it: write the full cost when it stops.
                    error.late.add_done_callback(lambda _: entry.ended("failed", "new"))
            else:
                entry.answered(t.result(), shared)

        task.add_done_callback(done)

    def join_or_start(
        req: AskRequest, request: Request, tenant: Tenant, on_step: StepCallback | None = None
    ) -> tuple[asyncio.Task[AskResponse], bool]:
        """The run answering this question, and whether another request had started
        it. Raises 429 or 503 when the request is turned away. Metered either way."""
        identity.current.set(tenant)  # copied into the run, for its trace
        check = "x-release-check" in request.headers  # our own test, not a visitor
        entry = meter.start(tenant, "check" if check else "web")
        key = req.model_dump_json()
        task = inflight.get(key)
        shared = task is not None
        try:
            if task is not None:
                rate_limit(request)
            else:
                admit(request)
                task = start(key, req, request.app.state.service, on_step)
        except HTTPException as e:
            entry.ended("rate_limited" if e.status_code == 429 else "busy")
            raise
        meter_run(entry, task, shared)
        return task, shared

    def rate_limit(request: Request) -> None:
        client = request.client.host if request.client else "unknown"
        if not limiter.allow(client):
            metrics.record_failure("rate_limited")
            raise HTTPException(
                status_code=429,
                detail="Too many questions. Please wait a minute.",
                headers={"Retry-After": str(limiter.retry_after(client))},
            )

    def admit(request: Request) -> None:
        """Rate limit per client, then a bounded queue for the single model."""
        rate_limit(request)
        if not gate.try_enter():
            metrics.record_failure("busy")
            raise HTTPException(status_code=503, detail="Busy. Please try again shortly.")

    async def run(
        req: AskRequest, service: AnswerService, on_step: StepCallback | None = None
    ) -> AskResponse:
        """Answer off the event loop (generation blocks for seconds). Caller has
        passed admit(); run() leaves the gate itself when the work is done, so neither a
        closed browser tab nor a timeout frees the slot while the model still works."""

        def waiting(ahead: int, eta_s: int) -> None:
            if on_step is not None:
                plural = "s" if ahead != 1 else ""
                on_step("queue", f"{ahead} question{plural} ahead of yours, about {eta_s} s")

        worker: asyncio.Task[AskResponse] | None = None
        started: float | None = None  # when this run got the model

        def failed(status: int, detail: str) -> RunFailed:
            metrics.record_failure("failed")
            return RunFailed(status, detail, late=worker if status == 504 else None)

        def free_slot(w: asyncio.Task[AskResponse]) -> None:
            """Called when the thread ends, also when that is after the timeout."""
            ok = not w.cancelled() and w.exception() is None
            fresh = ok and started is not None and not w.result().cached
            gate.release(time.perf_counter() - (started or 0.0) if fresh else None)
            gate.leave()

        try:
            if service.is_stored(req):
                # Asked before: no model work, so it does not wait in line.
                return finish(await asyncio.to_thread(service.answer, req, on_step))
            await gate.acquire(waiting)
            started = time.perf_counter()
            worker = asyncio.create_task(asyncio.to_thread(service.answer, req, on_step))
            worker.add_done_callback(free_slot)
            # Not wait_for: that would give up on the thread, which cannot be stopped, and
            # the next question would reach a model that is still busy with this one.
            await asyncio.wait({worker}, timeout=settings.request_timeout_s)
            if worker.done():
                return finish(worker.result())
        except Exception as e:
            # e.g. the model server is down: tell the user, keep the details in the log.
            log.exception("ask failed")
            raise failed(503, "The model is unavailable. Please try again shortly.") from e
        finally:
            if worker is None:  # else free_slot leaves the gate
                gate.leave()
        log.warning("ask timed out after %.0f s", settings.request_timeout_s)
        raise failed(504, "This took too long. Please ask again in a minute.")

    def finish(result: AskResponse) -> AskResponse:
        metrics.record(result)
        log.info(
            "ask id=%s refused=%s reason=%s cached=%s latency_ms=%d",
            result.request_id,
            result.refused,
            result.reason,
            result.cached,
            result.latency_ms,
        )
        return result

    def start(
        key: str, req: AskRequest, service: AnswerService, on_step: StepCallback | None
    ) -> asyncio.Task[AskResponse]:
        task = asyncio.ensure_future(run(req, service, on_step))
        inflight[key] = task

        def done(t: asyncio.Task[AskResponse]) -> None:
            if inflight.get(key) is t:
                del inflight[key]
            if not t.cancelled():
                t.exception()  # retrieved here, so an unwatched failure is not logged twice

        task.add_done_callback(done)
        return task

    if settings.mcp_http:
        from finsight import mcp_http

        def mcp_allow(client: str) -> bool:
            if limiter.allow(client):
                return True
            metrics.record_failure("rate_limited")
            meter.start(ids.for_address(client), "mcp").ended("rate_limited")
            return False

        @contextmanager
        def mcp_search(client: str) -> Iterator[None]:
            """Rate limit and meter one passage search, which runs no model."""
            entry = meter.start(ids.for_address(client), "mcp", "search")
            if not limiter.allow(client):
                metrics.record_failure("rate_limited")
                entry.ended("rate_limited")
                raise mcp_http.ToolRefused(mcp_http.RATE_LIMITED)
            try:
                yield
            except Exception:
                entry.ended("failed", "new")
                raise
            entry.ended("answered", "new")

        async def mcp_ask(req: AskRequest, client: str) -> AskResponse:
            """ask_10k through the same in-flight sharing and queue as /ask."""
            tenant = ids.for_address(client)
            identity.current.set(tenant)
            entry = meter.start(tenant, "mcp")
            key = req.model_dump_json()
            task = inflight.get(key)
            shared = task is not None
            if task is None:
                if not gate.try_enter():
                    metrics.record_failure("busy")
                    entry.ended("busy")
                    raise mcp_http.ToolRefused("Busy. Please try again shortly.")
                task = start(key, req, app.state.service, None)
            meter_run(entry, task, shared)
            try:
                return await asyncio.shield(task)
            except HTTPException as e:
                raise mcp_http.ToolRefused(str(e.detail)) from e

        mcp_server, mcp_route = mcp_http.build(
            lambda: app.state.service, mcp_ask, mcp_allow, mcp_search, name=product_id(settings)
        )
        app.router.routes.append(mcp_route)

    def loader_of(request: Request) -> CompanyLoader:
        loader: CompanyLoader | None = getattr(request.app.state, "loader", None)
        if loader is None:
            raise HTTPException(status_code=503, detail="Adding companies is not enabled here.")
        return loader

    @app.get("/companies")
    def companies_feature(request: Request) -> dict[str, object]:
        """Whether visitors can add a company by ticker on this deployment."""
        return {"enabled": getattr(request.app.state, "loader", None) is not None}

    @app.post("/companies", status_code=202)
    def add_company(
        body: AddCompanyRequest, request: Request, response: Response
    ) -> dict[str, object]:
        """Start loading the latest 10-K of `ticker` (or the one for `fiscal_year`)
        from SEC EDGAR; poll GET /companies/{ticker}?fiscal_year= until state is
        "ready" or "failed"."""
        from finsight.rag.live import LoaderBusy

        loader = loader_of(request)
        ticker, year = body.ticker.upper(), body.fiscal_year
        entry = meter.start(visitor(request, response), "web", "add_company")
        if not loader.would_start(ticker, year):
            entry.ended("answered", "stored")
            return asdict(loader.status(ticker, year))  # type: ignore[arg-type]
        client = request.client.host if request.client else "unknown"
        if not load_limiter.allow(client):
            entry.ended("rate_limited")
            raise HTTPException(
                status_code=429,
                detail="You can add a few companies per hour. Please try again later.",
                headers={"Retry-After": str(load_limiter.retry_after(client))},
            )
        try:
            # The download continues in the background; the row is completed when it ends.
            status = loader.request(
                ticker,
                year,
                on_done=lambda s: entry.ended(
                    "failed" if s.state == "failed" else "answered", "new"
                ),
            )
        except LoaderBusy as e:
            entry.ended("busy")
            raise HTTPException(status_code=409, detail=str(e)) from e
        except Exception:
            entry.ended("failed", "new")
            raise
        return asdict(status)

    @app.get("/companies/{ticker}")
    def company_status(
        ticker: str, request: Request, fiscal_year: int | None = None
    ) -> dict[str, object]:
        status = loader_of(request).status(ticker, fiscal_year)
        if status is None:
            raise HTTPException(status_code=404, detail="This company has not been requested.")
        return asdict(status)

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest, request: Request, response: Response) -> AskResponse:
        task, _ = join_or_start(req, request, visitor(request, response))
        return await asyncio.shield(task)

    @app.post("/ask/stream")
    async def ask_stream(req: AskRequest, request: Request) -> StreamingResponse:
        """Same answer as /ask, as newline-delimited JSON: one {"step", "text"}
        line per stage while it works, then {"result": AskResponse} or
        {"error", "status"}. The answer itself is sent only after the guardrails
        and the calculator have checked it, so nothing unverified is shown.
        The work continues if the client disconnects; the answer is cached."""
        loop = asyncio.get_running_loop()
        steps: asyncio.Queue[dict[str, str]] = asyncio.Queue()

        def on_step(key: str, text: str) -> None:  # runs in the worker thread
            loop.call_soon_threadsafe(steps.put_nowait, {"step": key, "text": text})

        with_cookie = Response()
        task, shared = join_or_start(req, request, visitor(request, with_cookie), on_step)
        if shared:
            steps.put_nowait({"step": "generate", "text": "Writing the answer"})

        async def lines() -> AsyncIterator[str]:
            get: asyncio.Future[dict[str, str]] | None = None
            try:
                while True:
                    get = asyncio.ensure_future(steps.get())
                    done, _ = await asyncio.wait({get, task}, return_when=asyncio.FIRST_COMPLETED)
                    if get in done:
                        yield json.dumps(get.result()) + "\n"
                        continue
                    break
                while not steps.empty():
                    yield json.dumps(steps.get_nowait()) + "\n"
                try:
                    result = task.result()
                except HTTPException as e:
                    yield json.dumps({"error": e.detail, "status": e.status_code}) + "\n"
                else:
                    yield json.dumps({"result": result.model_dump()}) + "\n"
            finally:
                if get is not None and not get.done():
                    get.cancel()

        stream = StreamingResponse(lines(), media_type="application/x-ndjson")
        if "set-cookie" in with_cookie.headers:
            stream.headers["set-cookie"] = with_cookie.headers["set-cookie"]
        return stream

    @app.get("/me")
    def my_usage(request: Request) -> dict[str, int]:
        """What this browser's anonymous id has used. Zeros for a browser without one."""
        tenant = ids.from_cookie(request.cookies.get(identity.COOKIE))
        return store.usage(tenant or ids.new())

    @app.delete("/me")
    def delete_my_data(request: Request, response: Response) -> dict[str, int]:
        """Remove this browser's id from everything the database holds, and the id itself.
        The rows' cost stays in the totals, linked to nobody."""
        tenant = ids.from_cookie(request.cookies.get(identity.COOKIE))
        response.delete_cookie(identity.COOKIE, httponly=True, samesite="lax")
        return {"deleted": meter.forget(tenant) if tenant else 0}

    return app
