"""Reading the item a question asks for, strictly: unsure means None."""

from __future__ import annotations

import pytest

from finsight.data.companies import FINANCEBENCH_TICKERS
from finsight.evals.search import EVERYDAY, label_of
from finsight.sec.asked import Asked, asked_item, one_year, other_years
from finsight.service import display_name

COMPANIES = {ticker: name for name, ticker in FINANCEBENCH_TICKERS.items()}


@pytest.mark.parametrize("key", EVERYDAY)
@pytest.mark.parametrize("ticker", ["AMCR", "JNJ", "MMM"])
def test_reads_every_tested_item_formal_and_everyday(key: str, ticker: str) -> None:
    name = COMPANIES[ticker]
    formal = f"What was {name}'s {label_of(key)} in fiscal 2023?"
    everyday = EVERYDAY[key].format(c=name.lower(), y=2023)
    assert asked_item(formal, ticker, COMPANIES) == Asked(key, 2023)
    assert asked_item(everyday, ticker, COMPANIES) == Asked(key, 2023)


@pytest.mark.parametrize(
    "name",
    [
        "BOEING CO",
        "AMAZON COM INC",
        "Meta Platforms, Inc.",
        "3M CO",
        "JPMORGAN CHASE & CO",
        "American Water Works Company, Inc.",
    ],
)
def test_reads_the_question_the_company_list_fills_in(name: str) -> None:
    question = f"What was {display_name(name)}'s total revenue in fiscal 2022?"
    assert asked_item(question, "ABC", {"ABC": name}) == Asked("revenue", 2022)


@pytest.mark.parametrize(
    ("question", "key", "year"),
    [
        ("NFLX research and development expense FY17", "rnd", 2017),
        ("What is Netflix's net income?", "net_income", None),
        ("What was Netflix Inc's net loss in 2017?", "net_income", 2017),
        ("What was Netflix.com's net income in 2017?", "net_income", 2017),
        ("What was Netflix's year-over-year revenue growth in 2017?", "revenue_growth", 2017),
        ("Netflix's FY2017 revenue growth? Answer in units of percents.", "revenue_growth", 2017),
        ("Netflix revenue growth from 2016 to 2017", "revenue_growth", 2017),
        (
            "Using only the information within the balance sheet, how much total assets did "
            "Netflix have at the end of FY2021? Answer in USD millions.",
            "total_assets",
            2021,
        ),
        ("What is the FY2018 capital expenditure amount (in USD millions) for Netflix?",
         "capex", 2018),
    ],
)  # fmt: skip
def test_reads_other_forms(question: str, key: str, year: int | None) -> None:
    assert asked_item(question, "NFLX", COMPANIES) == Asked(key, year)


@pytest.mark.parametrize(
    "question",
    [
        "What was Netflix's streaming revenue in 2023?",  # a part of revenue
        "What was Netflix's net income per share in 2023?",
        "What were Netflix's unit sales in 2023?",
        "How many units were Netflix's sales in 2023?",
        "What was Netflix's year-over-year net income in 2023?",
        "What was Netflix's yoy revenue in 2023?",
        "How did Netflix make its revenue in 2023?",
        "How does Netflix report revenue in 2023?",
        "Which units had net sales in 2023 at Netflix?",
        "What was Netflix's revenue in the third quarter of 2023?",
        "What were Netflix's revenue and net income in 2023?",  # two items
        "What was Netflix's net income in 2021, 2022 and 2023?",  # several years
        "What was Netflix's adjusted net income in 2023?",
        "What is Netflix's current ratio in 2023? Current ratio is defined as cash / debt.",
        "How much did Netflix make in 2023?",  # sales or profit
        "What are Netflix's main risks?",
        "In Europe, what was Netflix's revenue in 2023?",
        "What was Netflix's revenue (in Europe) in 2023?",
        "Consider only its streaming business. What was Netflix's revenue in 2023?",
    ],
)
def test_anything_uncertain_is_not_read(question: str) -> None:
    assert asked_item(question, "NFLX", COMPANIES) is None


@pytest.mark.parametrize("item", ["revenue", "net income", "total assets"])
@pytest.mark.parametrize("place", ["US", "U.S.", "us", "United States"])
def test_a_country_is_not_the_whole_company(item: str, place: str) -> None:
    for question in (
        f"What was Netflix's {place} {item} in 2017?",
        f"What was Netflix's {item} in the {place} in 2017?",
        f"What was Netflix's 2017 {item} in the {place}",
    ):
        assert asked_item(question, "NFLX", COMPANIES) is None


def test_tell_us_is_not_a_country() -> None:
    question = "Can you tell us Netflix's revenue in 2017?"
    assert asked_item(question, "NFLX", COMPANIES) == Asked("revenue", 2017)


def test_growth_needs_two_consecutive_years() -> None:
    assert one_year({2016, 2017}, "revenue_growth") == 2017
    assert one_year({2015, 2017}, "revenue_growth") is None
    assert one_year({2016, 2017}, "revenue") is None


MGM = (
    "Total revenue, 2022: $13,127,485 thousand [Source 2]\nTotal revenue, 2021: $9,680,140 thousand"
)


@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        ("MGM's total revenue in 2001 and 2022?", MGM, ([2001], [2021])),
        ("MGM's total revenue in 2020?", MGM, ([2020], [2021, 2022])),
        ("MGM's total revenue in 2022?", MGM, None),  # a further year is a comparison
        ("MGM's total revenue in 2021 and 2022?", MGM, None),
        ("MGM's total revenue in 2020, 2021 and 2022?", MGM, None),  # part of what was asked
        ("MGM's total revenue the year before 2023?", MGM, None),
        ("MGM's total revenue?", MGM, None),
        ("MGM's total revenue in 2020?", "Revenue was $5,162 million [Source 1]", None),
    ],
)
def test_figures_of_another_year_than_asked(
    question: str, answer: str, expected: tuple[list[int], list[int]] | None
) -> None:
    assert other_years(question, answer) == expected
