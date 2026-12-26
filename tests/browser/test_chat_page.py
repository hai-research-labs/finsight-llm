"""Every feature of the chat page, used as a visitor uses it. Add a test here with each new
feature: a control that disappears or stops working then fails the pull request."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("playwright.sync_api")
from playwright.sync_api import Page, expect

from tests.browser.conftest import Site

SALES = "What was Apple's total net sales in fiscal 2023?"


def ask(page: Page, question: str) -> None:
    before = page.locator("#log .msg.a, #log .msg.refused").count()
    page.locator("#question").fill(question)
    page.locator("#send").click()
    expect(page.locator("#log .msg.a, #log .msg.refused")).to_have_count(before + 1)


def last(page: Page) -> str:
    return str(page.locator("#log .msg").last.inner_text())


# ---- the chat ---------------------------------------------------------------------------


def test_an_empty_chat_offers_examples_and_shows_new_chat(page: Page) -> None:
    expect(page.get_by_text("Try an example below")).to_be_visible()
    expect(page.locator("#examples .chip")).to_have_count(4)
    # Visible from the start, so that nobody has to look for it; there is nothing to clear yet.
    expect(page.get_by_role("button", name="New chat")).to_be_visible()
    expect(page.get_by_role("button", name="New chat")).to_be_disabled()


def test_an_example_is_asked_with_one_click(page: Page) -> None:
    page.locator("#examples .chip").first.click()
    expect(page.locator("#log .msg.a, #log .msg.refused")).to_have_count(1)
    expect(page.locator("#log .q")).to_contain_text("Apple's total net sales")
    expect(page.locator("#examples")).to_be_hidden()


def test_new_chat_clears_the_conversation(page: Page) -> None:
    ask(page, SALES)
    page.get_by_role("button", name="New chat").click()
    expect(page.locator("#log .msg")).to_have_count(0)
    expect(page.locator("#examples")).to_be_visible()
    ask(page, "and in 2022?")  # no longer about Apple
    assert "394,328" not in last(page)


def test_new_chat_stays_in_view_in_a_long_conversation(page: Page) -> None:
    for _ in range(4):
        ask(page, SALES)
    page.locator("#question").scroll_into_view_if_needed()
    expect(page.get_by_role("button", name="New chat")).to_be_in_viewport()
    page.reload()
    expect(page.locator("#log .msg.a")).to_have_count(4)
    expect(page.get_by_role("button", name="New chat")).to_be_enabled()


def test_new_chat_works_while_an_answer_is_written(page: Page, site: Site) -> None:
    site.model.wait.clear()
    page.locator("#question").fill(SALES)
    page.locator("#send").click()
    expect(page.locator(".steps li.active")).to_be_visible()
    page.get_by_role("button", name="New chat").click()
    expect(page.locator("#log .msg")).to_have_count(0)
    site.model.wait.set()
    page.reload()
    expect(page.locator("#log .msg")).to_have_count(0)


def test_a_follow_up_uses_the_question_before(page: Page) -> None:
    ask(page, SALES)
    ask(page, "and in 2022?")
    assert "394,328" in last(page)
    assert "Interpreted as" in last(page)


def test_the_conversation_survives_another_page(page: Page) -> None:
    ask(page, SALES)
    page.goto("/architecture")
    page.goto("/")
    expect(page.locator("#log .msg.a")).to_contain_text("383,285")
    ask(page, "and in 2022?")
    assert "394,328" in last(page)


def test_a_question_goes_on_when_the_visitor_leaves_and_returns(page: Page, site: Site) -> None:
    site.model.wait.clear()
    page.locator("#question").fill(SALES)
    page.locator("#send").click()
    expect(page.locator(".steps li.active")).to_be_visible()
    page.goto("/architecture")
    page.goto("/")
    expect(page.locator(".clock")).to_be_visible()
    site.model.wait.set()
    expect(page.locator("#log .msg.a")).to_contain_text("383,285")


# ---- an answer --------------------------------------------------------------------------


def test_an_answer_shows_its_check_its_source_and_how_it_was_made(page: Page) -> None:
    ask(page, SALES)
    expect(page.locator(".check")).to_contain_text(re.compile("SEC verified"))
    page.get_by_text("Show the source passage").click()
    expect(page.locator(".sources .src")).to_contain_text("Total net sales were $383,285 million")
    page.get_by_text(re.compile("How this answer was made")).click()
    expect(page.locator(".trace ol")).to_contain_text("Language model")
    assert "undefined" not in last(page)


def test_a_calculation_shows_its_inputs_and_marks_them_in_the_source(page: Page) -> None:
    ask(page, "What share of Apple's net sales was spent on research in fiscal 2023?")
    expect(page.locator(".calc")).to_contain_text("= 7.8%")
    expect(page.locator(".calc tr")).to_have_count(3)
    page.get_by_text("Show the source passage").click()
    assert set(page.locator(".sources mark").all_inner_texts()) == {"29,915", "383,285"}


def test_several_years_come_as_a_table_with_links_to_the_reports(page: Page) -> None:
    ask(page, "Apple net sales from 2021 to 2023")
    rows = page.locator(".series tr")
    expect(rows).to_have_count(4)
    expect(rows.nth(2)).to_contain_text("394,328")
    links = page.locator(".series a")
    expect(links).to_have_count(3)
    assert (links.first.get_attribute("href") or "").startswith("https://www.sec.gov/Archives/")
    expect(page.locator(".check.verified")).to_be_visible()


def test_a_wrong_figure_is_withheld(page: Page) -> None:
    ask(page, "Apple made up net sales in fiscal 2023")
    assert "999,999" not in last(page)
    assert "not shown" in last(page)


def test_a_choice_is_asked_with_one_click(page: Page) -> None:
    ask(page, "What was Apple's margin in fiscal 2023?")
    choices = page.locator(".choices .chip")
    expect(choices).to_have_count(3)
    first = choices.first.inner_text()
    choices.first.click()
    expect(page.locator("#log .q").last).to_have_text(first)
    expect(page.locator("#log .msg.a, #log .msg.refused")).to_have_count(2)


def test_pasted_text_is_used_and_can_be_put_away(page: Page) -> None:
    page.get_by_role("button", name="Paste report text instead").click()
    page.locator("#context").fill("Annual report, pasted. Total revenue was $777 million in 2023.")
    ask(page, "What was total revenue in 2023?")
    assert "$777 million" in last(page)
    expect(page.locator(".check")).to_contain_text("Found in your text")
    page.get_by_role("button", name="Use the company list instead").click()
    expect(page.locator("#context")).to_be_hidden()
    ask(page, SALES)
    assert "383,285" in last(page)


def test_an_error_is_shown_and_the_next_question_works(page: Page) -> None:
    page.route("**/ask/stream", lambda route: route.abort(), times=1)
    page.locator("#question").fill(SALES)
    page.locator("#send").click()
    expect(page.locator("#log .msg.refused")).to_contain_text("Network error")
    page.locator("#question").fill(SALES)
    page.locator("#send").click()
    expect(page.locator("#log .msg.a")).to_contain_text("383,285")


# ---- the companies ----------------------------------------------------------------------


def test_the_company_list_can_be_searched_and_starts_a_question(page: Page) -> None:
    expect(page.locator("#libcount")).to_have_text("2 ready")
    page.locator("#filter").fill("micro")
    expect(page.locator("#companies button")).to_have_count(1)
    page.locator("#companies button").click()
    expect(page.locator("#question")).to_have_value(
        "What was Microsoft Corp's total revenue in fiscal 2023?"
    )
    page.locator("#filter").fill("zzz")
    expect(page.locator("#companies")).to_contain_text("Not added yet")


def test_a_company_can_be_added(page: Page) -> None:
    page.locator("#ticker").fill("12")
    page.locator("#addbtn").click()
    expect(page.locator("#addstatus")).to_contain_text("A ticker is 1-10 letters")
    page.locator("#ticker").fill("tsla")
    page.locator("#tyear").fill("1990")
    page.locator("#addbtn").click()
    expect(page.locator("#addstatus")).to_contain_text("The year should look like 2022")
    page.locator("#tyear").fill("2024")
    page.locator("#addbtn").click()
    expect(page.locator("#addstatus")).to_contain_text("Ready: Tesla, Inc., fiscal 2024")
    expect(page.locator("#libcount")).to_have_text("3 ready")
    page.locator("#addstatus").get_by_role("button", name="Ask about it").click()
    expect(page.locator("#question")).to_have_value(re.compile("Tesla, Inc.'s total revenue"))


def test_a_company_that_cannot_be_added_says_why(page: Page) -> None:
    page.locator("#ticker").fill("FAIL")
    page.locator("#addbtn").click()
    expect(page.locator("#addstatus")).to_contain_text("The SEC lists no company")


def test_an_unknown_company_can_be_added_inside_the_chat(page: Page) -> None:
    ask(page, "What was Tesla's revenue in fiscal 2023?")
    box = page.locator(".inline-load")
    box.get_by_label("Stock ticker").fill("TSLA")
    box.get_by_role("button", name="Add").click()
    expect(box).to_contain_text("Ready: Tesla, Inc.")


# ---- the page as a whole ----------------------------------------------------------------


def test_nothing_is_cut_off_at_the_side(page: Page) -> None:
    ask(page, SALES)
    ask(page, "Apple net sales from 2021 to 2023")
    wide = page.evaluate(
        "document.documentElement.scrollWidth - document.documentElement.clientWidth"
    )
    assert wide <= 0


def test_the_menu_opens_every_page(page: Page) -> None:
    for name in ("Architecture", "Development", "Integrations", "Performance", "Assistant"):
        page.locator("header nav").get_by_role("link", name=name).click()
        expect(page.locator("header nav a[aria-current=page]")).to_have_text(name)
        assert "{{" not in page.content()
