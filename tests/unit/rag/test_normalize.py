"""Spelling correction of finance terms and clarification of "margin"."""

from __future__ import annotations

import pytest

from finsight.rag.normalize import (
    clarify_margin,
    correct_spelling,
    name_words,
    suggest_companies,
)

NAMES = name_words(["Apple Inc.", "AAPL", "Marinus Pharmaceuticals", "Boeing"])


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is apples Marin % in 2026?", "What is apples margin % in 2026?"),
        ("What was Apple's revnue in 2023?", "What was Apple's revenue in 2023?"),
        ("Microsoft operatng incme 2024", "Microsoft operating income 2024"),
        ("How much went to reserch and developmnt?", "How much went to research and development?"),
        ("What were the dividents?", "What were the dividends?"),
        ("AWK reve from 2020 to 2022", "AWK revenue from 2020 to 2022"),  # cut off
        ("awk reven 2021", "awk revenue 2021"),
    ],
)
def test_misspelt_terms_are_corrected(question: str, expected: str) -> None:
    fixed, changes = correct_spelling(question, NAMES)
    assert fixed == expected
    assert changes


@pytest.mark.parametrize(
    "question",
    [
        "What are the main risk factors for Boeing?",
        "Describe Apple's business model",
        "What does Costco sell?",
        "Who audits Apple and what was their opinion?",
        "What was Marinus Pharmaceuticals' revenue?",  # a company name, not "margin"
        "What was Apple's oper income?",  # operating or operations: not guessed
    ],
)
def test_ordinary_words_and_names_are_left_alone(question: str) -> None:
    assert correct_spelling(question, NAMES) == (question, [])


def test_misspelt_company_name_is_corrected() -> None:
    fixed, changes = correct_spelling("aple revenue in 2017", NAMES, names=["apple", "boeing"])
    assert fixed == "apple revenue in 2017"
    assert changes == [("aple", "apple")]


COMPANIES = [["Boeing"], ["Microsoft"], ["Netflix"], ["Johnson & Johnson", "Jnj"], ["Block"]]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("oeing's net income 2022", "Boeing's net income 2022"),
        ("What was beoing revenue in 2022?", "What was Boeing revenue in 2022?"),
        ("netfl revenue 2021", "Netflix revenue 2021"),
        ("jonson & jonson revenue 2022", "Johnson & Johnson revenue 2022"),
    ],
)
def test_misspelt_company_is_offered_to_choose(question: str, expected: str) -> None:
    assert suggest_companies(question, COMPANIES) == [expected]


@pytest.mark.parametrize(
    "question",
    ["Ford revenue 2022", "BlackRock revenue 2022", "What was the total income last year?"],
)
def test_other_companies_and_ordinary_words_get_no_suggestion(question: str) -> None:
    assert suggest_companies(question, COMPANIES) == []


def test_unqualified_margin_offers_three_questions() -> None:
    assert clarify_margin("What was Apple's margin in 2023?") == [
        "What was Apple's gross margin in 2023?",
        "What was Apple's operating margin in 2023?",
        "What was Apple's net profit margin in 2023?",
    ]


@pytest.mark.parametrize(
    "question",
    [
        "What was Apple's gross margin?",
        "Operating margins of Ford",
        "What was revenue?",
        "What is the FY2019 - FY2021 3 year average unadjusted operating income % margin?",
        "What is the FY2022 unadjusted EBITDA % margin for PepsiCo?",
        "What is Coca Cola's FY2021 COGS % margin?",
        "What is the net profit margin of Best Buy?",
    ],
)
def test_qualified_margin_needs_no_clarification(question: str) -> None:
    assert clarify_margin(question) == []
