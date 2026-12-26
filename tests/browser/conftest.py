"""The real app with a stand-in for the model, the library and the SEC, and a browser.

Runs with `uv run --group browser pytest tests/browser` and in CI. It uses the installed
Chrome, or the browser that BROWSER_PATH names. Without Playwright these tests are left out.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from importlib.util import find_spec
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import uvicorn

from finsight.api import create_app
from finsight.config import Settings
from finsight.llm import FakeLLM
from finsight.prompts import Message
from finsight.rag.live import LoadStatus
from finsight.schemas import Filters
from finsight.sec.series import SeriesLookup
from finsight.service import Passage

if TYPE_CHECKING:
    from playwright.sync_api import Browser, Page

if find_spec("playwright") is None:  # not installed by default
    collect_ignore_glob = ["test_*.py"]

PASSAGE = (
    "Total net sales were $383,285 million in fiscal 2023 and $394,328 million in fiscal 2022. "
    "Research and development expense was $29,915 million in fiscal 2023."
)
SALES = {2021: 365_817, 2022: 394_328, 2023: 383_285}  # USD millions


class Library:
    """Apple and Microsoft, one passage; `added` holds the companies a visitor loads."""

    def __init__(self) -> None:
        self.names = {"AAPL": "Apple Inc.", "MSFT": "MICROSOFT CORP"}
        self.index = SimpleNamespace(companies=self.names, catalog=self.catalog, size=1)

    def catalog(self) -> dict[str, tuple[str, set[int]]]:
        return {ticker: (name, {2022, 2023}) for ticker, name in self.names.items()}

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        found = [Passage(PASSAGE, "Apple 10-K FY2023, Item 8")]
        return found if re.search("apple", question, re.IGNORECASE) else []


class Loader:
    """Adds a company at once; "FAIL" is a ticker the SEC does not know."""

    def __init__(self, library: Library) -> None:
        self.library = library
        self.done: dict[str, LoadStatus] = {}

    def would_start(self, ticker: str, year: int | None) -> bool:
        return ticker not in self.done

    def status(self, ticker: str, year: int | None) -> LoadStatus | None:
        return self.done.get(ticker)

    def request(
        self, ticker: str, year: int | None, on_done: Callable[[LoadStatus], None]
    ) -> LoadStatus:
        if ticker == "FAIL":
            status = LoadStatus(ticker, "failed", "The SEC lists no company with this ticker.")
        else:
            self.library.names[ticker] = "Tesla, Inc."
            status = LoadStatus(ticker, "ready", "", year, "Tesla, Inc.", year or 2025)
        self.done[ticker] = status
        on_done(status)
        # The page then asks for the state, as it does while a report is loading.
        return LoadStatus(ticker, "reading", "Reading the report", year)


class Sec:
    def lookup(self, ticker: str) -> tuple[int, str]:
        return 320193, "Apple Inc."

    def company_facts(self, cik: int) -> dict[str, Any]:
        rows = [
            {
                "val": millions * 1e6,
                "start": f"{year - 1}-10-01",
                "end": f"{year}-09-30",
                "filed": f"{year}-11-03",
                "accn": f"0000320193-{year % 100}-000106",
                "form": "10-K",
            }
            for year, millions in SALES.items()
        ]
        return {"cik": cik, "facts": {"us-gaap": {"Revenues": {"units": {"USD": rows}}}}}


class Model:
    """Answers with a figure of the passage. `wait` holds every answer back until it is set."""

    def __init__(self) -> None:
        self.wait = threading.Event()
        self.wait.set()

    def reply(self, messages: Sequence[Message]) -> str:
        assert self.wait.wait(20)
        prompt = messages[-1]["content"]
        question = prompt.lower().rsplit("question", 1)[-1]
        if "pasted" in prompt:
            return "Total revenue: $777 million [Source 1]"
        if "share" in question:
            return (
                "Inputs:\nA = Research and development, 2023: $29,915 million [Source 1]\n"
                "B = Total net sales, 2023: $383,285 million [Source 1]\n"
                "Formula: A / B * 100\nAnswer: 7.8% [Source 1]"
            )
        if "made up" in question:
            return "Total net sales were $999,999 million [Source 1]"
        year = 2022 if "2022" in question else 2023
        return f"Total net sales, {year}: ${SALES[year]:,} million [Source 1]"


class Site:
    def __init__(self) -> None:
        self.model = Model()
        library = Library()
        settings = Settings(
            backend="fake",
            answer_format="show_work",
            rate_limit_per_minute=10_000,
            company_loads_per_hour=10_000,
            answer_cache_size=0,
        )
        app = create_app(settings, llm=FakeLLM(self.model.reply), retriever=library)
        self.server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        end = time.monotonic() + 20
        while not self.server.started:
            assert time.monotonic() < end, "the app did not start"
            time.sleep(0.02)
        app.state.loader = Loader(library)
        app.state.service.series = SeriesLookup(
            Sec,
            lambda: dict(library.names),
            lambda: {ticker: years for ticker, (_, years) in library.catalog().items()},
        )
        app.state.service.parts = None
        self.url = f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"

    def close(self) -> None:
        self.model.wait.set()
        self.server.should_exit = True
        self.thread.join(10)


@pytest.fixture
def site() -> Iterator[Site]:
    running = Site()
    yield running
    running.close()


@pytest.fixture(scope="session")
def browser() -> Iterator[Browser]:
    from playwright.sync_api import sync_playwright

    path = os.environ.get("BROWSER_PATH")
    with sync_playwright() as p:
        started = (
            p.chromium.launch(executable_path=path) if path else p.chromium.launch(channel="chrome")
        )
        yield started
        started.close()


# A laptop, a small laptop and a phone.
SIZES = {"laptop": (1440, 900), "small laptop": (1280, 640), "phone": (390, 664)}


@pytest.fixture(params=SIZES)
def page(request: pytest.FixtureRequest, site: Site, browser: Browser) -> Iterator[Page]:
    """The chat page in a new browser. An error in the page's script fails the test."""
    width, height = SIZES[request.param]
    context = browser.new_context(viewport={"width": width, "height": height}, base_url=site.url)
    context.set_default_timeout(8000)
    opened = context.new_page()
    errors: list[str] = []
    opened.on("pageerror", lambda e: errors.append(str(e)))
    opened.goto("/")
    yield opened
    context.close()
    assert not errors
