"""Add a company while the app runs: ticker -> latest 10-K from SEC EDGAR -> searchable.

The library built at image time holds a fixed set of filings. A visitor can
add any US listed company by ticker: the server downloads that company's most
recent 10-K from EDGAR, splits it into chunks, embeds them, and adds them as a
separate small index. Added companies live in memory only (lost on restart),
at most `max_companies` of them; the least recently added is dropped first.

Each added company gets its own HybridIndex instead of rebuilding one big
index, so adding a company costs only that filing's embeddings (no re-ranking
of the 20k library chunks) and searches stay as fast as before.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from finsight.rag.filings import filing_chunks
from finsight.rag.index import Chunk, Embedder, Hit, HybridIndex
from finsight.rag.parse import html_to_text
from finsight.sec.edgar import EdgarError, FilingRef

log = logging.getLogger("finsight")

State = Literal["downloading", "reading", "indexing", "ready", "failed"]


class Edgar(Protocol):
    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef: ...

    def fetch_html(self, ref: FilingRef) -> str: ...


def load_key(ticker: str, fiscal_year: int | None = None) -> str:
    """ "TSLA" for the latest 10-K, "TSLA@2022" for a chosen fiscal year."""
    return ticker.upper() if fiscal_year is None else f"{ticker.upper()}@{fiscal_year}"


def _ticker_of(key: str) -> str:
    return key.split("@", 1)[0]


class LiveIndex(Protocol):
    """What the loader needs from a store: CompositeIndex (memory) or QdrantIndex."""

    embedder: Embedder

    def add(self, key: str, index: HybridIndex, max_companies: int) -> None: ...
    def has_added(self, key: str) -> bool: ...
    def holder(self, company: str, fiscal_year: int) -> str | None: ...
    def base_years(self, ticker: str) -> set[int]: ...
    def library_company(self, ticker: str) -> str | None: ...


class CompositeIndex:
    """The built library plus companies added at run time, behind the
    HybridIndex interface the retriever uses (chunks, companies, search)."""

    def __init__(self, base: HybridIndex) -> None:
        self.base = base
        self.embedder: Embedder = base.embedder
        self._added: OrderedDict[str, HybridIndex] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, key: str, index: HybridIndex, max_companies: int) -> None:
        """`key` is a load_key: one company can be added for several years."""
        with self._lock:
            added = OrderedDict(self._added)
            added[key] = index
            added.move_to_end(key)
            while len(added) > max_companies:
                dropped, _ = added.popitem(last=False)
                log.info("dropped added company %s (limit %d)", dropped, max_companies)
            self._added = added  # swap, so readers never see a half-updated dict

    def added(self) -> dict[str, HybridIndex]:
        return dict(self._added)

    def has_added(self, key: str) -> bool:
        return key in self._added

    def holder(self, company: str, fiscal_year: int) -> str | None:
        """The ticker already holding this company's filing for the year, if any.
        Share classes (GOOG, GOOGL) are one company with one 10-K."""
        name = company.lower()
        for ticker, index in self._added.items():
            first = index.chunks[0] if index.chunks else None
            if first and first.company.lower() == name and first.fiscal_year == fiscal_year:
                return ticker
        for c in self.base.chunks:
            if c.company.lower() == name and c.fiscal_year == fiscal_year:
                return c.ticker
        return None

    def base_years(self, ticker: str) -> set[int]:
        return {c.fiscal_year for c in self.base.chunks if c.ticker == ticker}

    def library_company(self, ticker: str) -> str | None:
        return self.base.companies.get(ticker)

    def added_keys(self) -> list[str]:
        return list(self._added)

    def catalog(self) -> dict[str, tuple[str, set[int]]]:
        """ticker -> (company, fiscal years), library and added together."""
        out: dict[str, tuple[str, set[int]]] = {}
        for c in self.chunks:
            _, years = out.setdefault(c.ticker, (c.company, set()))
            years.add(c.fiscal_year)
        return out

    @property
    def chunks(self) -> list[Chunk]:
        out = list(self.base.chunks)
        for index in self._added.values():
            out.extend(index.chunks)
        return out

    @property
    def companies(self) -> dict[str, str]:
        out = dict(self.base.companies)
        for index in self._added.values():
            out.update(index.companies)
        return out

    def search(
        self, query: str, k: int = 4, tickers: Iterable[str] | None = None, **kwargs: object
    ) -> list[Hit]:
        wanted = {t.upper() for t in tickers} if tickers else set()
        added = self._added
        parts: list[HybridIndex] = [i for key, i in added.items() if _ticker_of(key) in wanted]
        added_tickers = {_ticker_of(key) for key in added}
        # A company can be in both: older years in the library, the latest added.
        if not wanted or wanted - added_tickers or wanted & self.base.companies.keys():
            parts.insert(0, self.base)
        hits: list[Hit] = []
        for index in parts:
            hits += index.search(query, k=k, tickers=tickers, **kwargs)  # type: ignore[arg-type]
        # Fused scores come from the same RRF formula in every index. The same text
        # twice (a company loaded under two share classes) would waste a slot.
        out: list[Hit] = []
        seen: set[str] = set()
        for hit in sorted(hits, key=lambda h: h.score, reverse=True):
            if hit.chunk.text not in seen:
                seen.add(hit.chunk.text)
                out.append(hit)
        return out[:k]


@dataclass(frozen=True)
class LoadStatus:
    ticker: str
    state: State
    message: str
    requested_year: int | None = None  # None: the latest 10-K
    company: str | None = None
    fiscal_year: int | None = None
    chunks: int = 0
    updated: float = field(default_factory=time.time)


class LoaderBusy(RuntimeError):
    pass


class CompanyLoader:
    """Loads one company at a time in a background thread. Status is kept per
    ticker so the page can poll it."""

    def __init__(
        self,
        index: LiveIndex,
        edgar: Callable[[], Edgar],
        max_companies: int = 20,
        max_chunks: int = 1500,
        max_words: int = 300,
    ) -> None:
        self.index = index
        self._edgar = edgar
        self.max_companies = max_companies
        self.max_chunks = max_chunks
        self.max_words = max_words
        self._status: dict[str, LoadStatus] = {}
        self._busy = threading.Lock()

    def status(self, ticker: str, fiscal_year: int | None = None) -> LoadStatus | None:
        key = load_key(ticker, fiscal_year)
        if key in self._status:
            return self._status[key]
        if self.index.has_added(key):  # stored before a restart
            return self._already(key, fiscal_year)
        if fiscal_year is None and self.index.library_company(key):
            return self._already(key)
        return None

    def would_start(self, ticker: str, fiscal_year: int | None = None) -> bool:
        """False when this filing is loaded or loading, so a repeat costs nothing.
        A library company is still checked once: its latest 10-K may be newer
        than the years the library holds."""
        key = load_key(ticker, fiscal_year)
        current = self._status.get(key)
        if current is None:
            return not self.index.has_added(key)
        if current.state == "failed":
            return True
        if current.state == "ready":
            return not (current.chunks == 0 or self.index.has_added(key))
        return False

    def request(
        self,
        ticker: str,
        fiscal_year: int | None = None,
        on_done: Callable[[LoadStatus], None] | None = None,
    ) -> LoadStatus:
        """Start loading the latest 10-K of `ticker` (or the one for `fiscal_year`)
        unless it is ready or already loading. Raises LoaderBusy while another
        company is being loaded. `on_done` gets the status when this request's work ends, at
        once if there is none, else on the loading thread."""
        key = load_key(ticker, fiscal_year)
        if not self.would_start(ticker, fiscal_year):
            current: LoadStatus = self.status(ticker, fiscal_year)  # type: ignore[assignment]
            if on_done is not None:
                on_done(current)
            return current
        if not self._busy.acquire(blocking=False):
            raise LoaderBusy("Another company is being loaded. Please try again in a minute.")
        which = "latest annual report" if fiscal_year is None else f"fiscal {fiscal_year} report"
        status = self._set(
            key,
            "downloading",
            f"Finding the {which} on SEC EDGAR",
            ticker=ticker.upper(),
            requested_year=fiscal_year,
        )
        threading.Thread(target=self._run, args=(key, on_done), daemon=True).start()
        return status

    def run_now(self, ticker: str, fiscal_year: int | None = None) -> LoadStatus:
        """Synchronous load (debug script, MCP). Same rules as request()."""
        key = load_key(ticker, fiscal_year)
        if not self.would_start(ticker, fiscal_year):
            return self.status(ticker, fiscal_year)  # type: ignore[return-value]
        if not self._busy.acquire(blocking=False):
            raise LoaderBusy("Another company is being loaded. Please try again in a minute.")
        self._set(
            key,
            "downloading",
            "Finding the report",
            ticker=ticker.upper(),
            requested_year=fiscal_year,
        )
        self._run(key)
        return self._status[key]

    def _already(self, key: str, fiscal_year: int | None = None) -> LoadStatus:
        ticker = _ticker_of(key)
        years = sorted(self.index.base_years(ticker), reverse=True)
        return LoadStatus(
            ticker,
            "ready",
            "Already loaded",
            requested_year=fiscal_year,
            company=self.index.library_company(ticker),
            fiscal_year=fiscal_year or (years[0] if years else None),
        )

    def _set(self, key: str, state: State, message: str, **kw: object) -> LoadStatus:
        prev = self._status.get(key)
        base = prev if prev else LoadStatus(_ticker_of(key), state, message)
        status = replace(base, state=state, message=message, updated=time.time(), **kw)  # type: ignore[arg-type]
        self._status[key] = status
        return status

    def _find(self, edgar: Edgar, ticker: str, fiscal_year: int | None) -> FilingRef:
        try:
            return edgar.find_10k(ticker, fiscal_year)
        except EdgarError:
            if fiscal_year is None:
                raise
            # The visitor may name a year ending in January differently from the company.
            return edgar.find_10k(ticker, fiscal_year + 1)

    def _run(self, key: str, on_done: Callable[[LoadStatus], None] | None = None) -> None:
        start = time.perf_counter()
        ticker = _ticker_of(key)
        requested = self._status[key].requested_year if key in self._status else None
        try:
            edgar = self._edgar()
            ref = self._find(edgar, ticker, requested)
            if ref.fiscal_year in self.index.base_years(ticker):
                latest = " is the latest" if requested is None else ""
                self._set(
                    key,
                    "ready",
                    f"Already loaded: {ref.company}, fiscal {ref.fiscal_year}{latest}",
                    company=ref.company,
                    fiscal_year=ref.fiscal_year,
                    chunks=0,
                )
                return
            other = self.index.holder(ref.company, ref.fiscal_year)
            if other is not None:
                self._set(
                    key,
                    "ready",
                    f"Already loaded as {other}: {ref.company}, fiscal {ref.fiscal_year}",
                    company=ref.company,
                    fiscal_year=ref.fiscal_year,
                    chunks=0,
                )
                return
            self._set(
                key,
                "downloading",
                f"Downloading {ref.company}'s 10-K for fiscal {ref.fiscal_year}",
                company=ref.company,
                fiscal_year=ref.fiscal_year,
            )
            html = edgar.fetch_html(ref)
            self._set(key, "reading", "Splitting the report into sections and passages")
            chunks = filing_chunks(ref, html_to_text(html), self.max_words)
            if not chunks:
                raise EdgarError("the filing has no readable text")
            chunks = _limit(chunks, self.max_chunks)
            self._set(
                key,
                "indexing",
                f"Indexing {len(chunks)} passages for search (about a minute)",
                chunks=len(chunks),
            )
            index = HybridIndex.build(chunks, self.index.embedder)
            self.index.add(key, index, self.max_companies)
            self._set(key, "ready", f"Ready: {ref.company}, fiscal {ref.fiscal_year}")
            log.info(
                "added %s FY%d: %d chunks in %.0f s",
                key,
                ref.fiscal_year,
                len(chunks),
                time.perf_counter() - start,
            )
        except EdgarError as e:
            log.warning("add %s failed: %s", ticker, e)
            self._set(key, "failed", _friendly(str(e)))
        except Exception:
            log.exception("add %s failed", ticker)
            self._set(key, "failed", "Loading failed. Please try again later.")
        finally:
            ended = self._status[key]  # before another load of it can start
            self._busy.release()
            if on_done is not None:
                on_done(ended)


def _limit(chunks: Sequence[Chunk], max_chunks: int) -> list[Chunk]:
    """Very long filings (banks: 2,000+ chunks) are capped to bound memory and
    indexing time. Financial statements (Item 8) and MD&A (Item 7) are kept first."""
    if len(chunks) <= max_chunks:
        return list(chunks)
    priority = ("Item 8.", "Item 7.", "Item 7A.", "Item 1A.", "Item 1.")

    def rank(c: Chunk) -> int:
        for i, p in enumerate(priority):
            if c.section.startswith(p):
                return i
        return len(priority)

    keep = set(sorted(range(len(chunks)), key=lambda i: rank(chunks[i]))[:max_chunks])
    return [c for i, c in enumerate(chunks) if i in keep]


def _friendly(error: str) -> str:
    if error.startswith("Unknown ticker"):
        return "No US listed company with that ticker was found on SEC EDGAR."
    if error.startswith("No 10-K"):
        return "This company has no annual report (10-K) on SEC EDGAR."
    return "SEC EDGAR could not be reached or returned an error. Please try again later."
