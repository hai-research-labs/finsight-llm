"""The other pages in a browser: the Performance page's figures, and that every page works."""

from __future__ import annotations

import re

import pytest
from playwright.sync_api import Page, expect

from tests.browser.conftest import Site
from tests.browser.test_chat_page import ask

PAGES = ["/", "/architecture", "/development", "/integrations", "/performance"]
STATS = {
    "all_visitors": {
        "since": "2026-12-23T00:00:00Z",
        "questions": 1200,
        "stored_answers": 200,
        "answered": 900,
        "declined": 300,
        "failed": 7,
        "calculations": 40,
        "calculations_corrected": 3,
        "blocked_by_checks": 25,
        "declined_by_reason": {"ungrounded_numbers": 20, "share_price": 5},
        "rate_limited": 11,
        "busy": 2,
    },
    "latency_ms": {
        "new_answer": {"p50": 21_400, "p95": 33_000, "n": 80},
        "search": {"p50": 120, "p95": 400, "n": 80},
        "model": {"p50": 20_000, "p95": 31_000, "n": 80},
        "stored_answer": {"p50": None, "p95": None, "n": 0},
    },
    "latency_window": 500,
    "model_reading_tokens_per_s": 130,
}


def test_the_performance_page_shows_the_counts(page: Page, site: Site) -> None:
    page.route("**/stats", lambda route: route.fulfill(json=STATS))
    page.goto(f"{site.url}/performance")
    expect(page.locator("#live")).to_contain_text("Live")
    expect(page.locator("#t-questions")).to_have_text("1,200")
    expect(page.locator("#t-stored")).to_have_text("200 asked before")
    expect(page.locator("#t-answered-x")).to_have_text("75% of 1,200 answered or declined")
    expect(page.locator("#t-failed")).to_have_text("7")
    expect(page.locator("#lat tr").first).to_contain_text("21.4 s")
    expect(page.locator("#lat tr").last).to_contain_text("\u2013")  # none yet
    expect(page.locator("#speed")).to_contain_text("130 tokens per second")
    checks = page.locator("#checks")
    expect(checks).to_contain_text("a figure was not in its source")
    expect(checks).to_contain_text("Asked for a share price")
    expect(checks).not_to_contain_text("ungrounded_numbers")


def test_the_performance_page_works_with_the_real_counts(page: Page, site: Site) -> None:
    page.goto(f"{site.url}/performance")
    expect(page.locator("#live")).to_contain_text("Live")
    expect(page.locator("#t-questions")).to_have_text(re.compile(r"^[\d,]+$"))
    expect(page.locator("#lat tr")).to_have_count(4)


def test_the_performance_page_says_when_the_server_is_away(page: Page, site: Site) -> None:
    page.route("**/stats", lambda route: route.abort())
    page.goto(f"{site.url}/performance")
    expect(page.locator("#live")).to_have_text("The server could not be reached")


def test_your_session_counts_the_questions_of_this_chat(page: Page, site: Site) -> None:
    ask(page, "What were Apple's net sales in 2023?")
    ask(page, "Should I buy Apple stock?")
    page.goto(f"{site.url}/performance")
    expect(page.locator("#s-questions")).to_have_text("2")
    expect(page.locator("#s-answered")).to_have_text("1")
    expect(page.locator("#s-declined")).to_have_text("1")


@pytest.mark.parametrize("path", PAGES)
def test_every_page_fits_the_screen_and_its_links_work(page: Page, site: Site, path: str) -> None:
    page.goto(site.url + path, wait_until="networkidle")  # also the figures that a script adds
    expect(page.locator("h1").first).to_be_visible()
    root = "document.documentElement"
    assert page.evaluate(f"{root}.scrollWidth <= {root}.clientWidth + 1")
    # The visitor's device may have a wider font than the one that runs this test.
    page.add_style_tag(content="* { font-family: 'DejaVu Sans', Verdana !important; }")
    assert page.evaluate(f"{root}.scrollWidth <= {root}.clientWidth + 1")
    links = page.eval_on_selector_all("a[href]", "all => all.map(a => a.href)")
    for link in {link for link in links if link.startswith(site.url)}:
        address, _, anchor = link.partition("#")
        reply = page.request.get(address)
        assert reply.ok, link
        if anchor:
            assert f'id="{anchor}"' in reply.text(), link
