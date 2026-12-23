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

from finsight.rag.edgar import EdgarError, FilingRef
from finsight.rag.filings import filing_chunks
from finsight.rag.index import Chunk, Embedder, Hit, HybridIndex
from finsight.rag.parse import html_to_text

log = logging.getLogger("finsight")

State = Literal["downloading", "reading", "indexing", "ready", "failed"]


class Edgar(Protocol):
    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef: ...

    def fetch_html(self, ref: FilingRef) -> str: ...


class CompositeIndex:
    """The built library plus companies added at run time, behind the
    HybridIndex interface the retriever uses (chunks, companies, search)."""

    def __init__(self, base: HybridIndex) -> None:
        self.base = base
        self.embedder: Embedder = base.embedder
        self._added: OrderedDict[str, HybridIndex] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, ticker: str, index: HybridIndex, max_companies: int) -> None:
        with self._lock:
            added = OrderedDict(self._added)
            added[ticker] = index
            added.move_to_end(ticker)
            while len(added) > max_companies:
                dropped, _ = added.popitem(last=False)
                log.info("dropped added company %s (limit %d)", dropped, max_companies)
            self._added = added  # swap, so readers never see a half-updated dict

    def added(self) -> dict[str, HybridIndex]:
        return dict(self._added)

    def has_added(self, ticker: str) -> bool:
        return ticker in self._added

    def base_years(self, ticker: str) -> set[int]:
        return {c.fiscal_year for c in self.base.chunks if c.ticker == ticker}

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
        parts: list[HybridIndex] = [added[t] for t in wanted if t in added]
        # A company can be in both: older years in the library, the latest added.
        if not wanted or wanted - added.keys() or wanted & self.base.companies.keys():
            parts.insert(0, self.base)
        hits: list[Hit] = []
        for index in parts:
            hits += index.search(query, k=k, tickers=tickers, **kwargs)  # type: ignore[arg-type]
        # Fused scores come from the same RRF formula in every index.
        return sorted(hits, key=lambda h: h.score, reverse=True)[:k]


@dataclass(frozen=True)
class LoadStatus:
    ticker: str
    state: State
    message: str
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
        index: CompositeIndex,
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

    def status(self, ticker: str) -> LoadStatus | None:
        ticker = ticker.upper()
        if ticker in self._status:
            return self._status[ticker]
        if ticker in self.index.base.companies:
            return self._already(ticker)
        return None

    def would_start(self, ticker: str) -> bool:
        """False when `ticker` is loaded or loading, so a repeat costs nothing.
        A library company is still checked once: its latest 10-K may be newer
        than the years the library holds."""
        current = self._status.get(ticker.upper())
        if current is None:
            return True
        if current.state == "failed":
            return True
        if current.state == "ready":
            return not (current.chunks == 0 or self.index.has_added(ticker.upper()))
        return False

    def request(self, ticker: str) -> LoadStatus:
        """Start loading `ticker` unless it is ready or already loading.
        Raises LoaderBusy while another company is being loaded."""
        ticker = ticker.upper()
        if not self.would_start(ticker):
            return self._status[ticker]
        if not self._busy.acquire(blocking=False):
            raise LoaderBusy("Another company is being loaded. Please try again in a minute.")
        status = self._set(ticker, "downloading", "Finding the latest annual report on SEC EDGAR")
        threading.Thread(target=self._run, args=(ticker,), daemon=True).start()
        return status

    def run_now(self, ticker: str) -> LoadStatus:
        """Synchronous load (debug script, MCP). Same rules as request()."""
        ticker = ticker.upper()
        if not self.would_start(ticker):
            return self._status[ticker]
        if not self._busy.acquire(blocking=False):
            raise LoaderBusy("Another company is being loaded. Please try again in a minute.")
        self._run(ticker)
        return self._status[ticker]

    def _already(self, ticker: str) -> LoadStatus:
        years = sorted(self.index.base_years(ticker), reverse=True)
        return LoadStatus(
            ticker,
            "ready",
            "Already loaded",
            company=self.index.base.companies[ticker],
            fiscal_year=years[0] if years else None,
        )

    def _set(self, ticker: str, state: State, message: str, **kw: object) -> LoadStatus:
        prev = self._status.get(ticker)
        base = prev if prev else LoadStatus(ticker, state, message)
        status = replace(base, state=state, message=message, updated=time.time(), **kw)  # type: ignore[arg-type]
        self._status[ticker] = status
        return status

    def _run(self, ticker: str) -> None:
        start = time.perf_counter()
        try:
            edgar = self._edgar()
            ref = edgar.find_10k(ticker)
            if ref.fiscal_year in self.index.base_years(ticker):
                self._set(
                    ticker,
                    "ready",
                    f"Already loaded: {ref.company}, fiscal {ref.fiscal_year} is the latest",
                    company=ref.company,
                    fiscal_year=ref.fiscal_year,
                    chunks=0,
                )
                return
            self._set(
                ticker,
                "downloading",
                f"Downloading {ref.company}'s 10-K for fiscal {ref.fiscal_year}",
                company=ref.company,
                fiscal_year=ref.fiscal_year,
            )
            html = edgar.fetch_html(ref)
            self._set(ticker, "reading", "Splitting the report into sections and passages")
            chunks = filing_chunks(ref, html_to_text(html), self.max_words)
            if not chunks:
                raise EdgarError("the filing has no readable text")
            chunks = _limit(chunks, self.max_chunks)
            self._set(
                ticker,
                "indexing",
                f"Indexing {len(chunks)} passages for search (about a minute)",
                chunks=len(chunks),
            )
            index = HybridIndex.build(chunks, self.index.embedder)
            self.index.add(ticker, index, self.max_companies)
            self._set(ticker, "ready", f"Ready: {ref.company}, fiscal {ref.fiscal_year}")
            log.info(
                "added %s FY%d: %d chunks in %.0f s",
                ticker,
                ref.fiscal_year,
                len(chunks),
                time.perf_counter() - start,
            )
        except EdgarError as e:
            log.warning("add %s failed: %s", ticker, e)
            self._set(ticker, "failed", _friendly(str(e)))
        except Exception:
            log.exception("add %s failed", ticker)
            self._set(ticker, "failed", "Loading failed. Please try again later.")
        finally:
            self._busy.release()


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
