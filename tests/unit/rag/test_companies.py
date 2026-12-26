"""Questions about two companies are answered with a question for each of them."""

from __future__ import annotations

import pytest

from finsight.rag.companies import one_at_a_time

COMPANIES = {
    "ADBE": "Adobe Inc.",
    "AAPL": "Apple Inc.",
    "JNJ": "Johnson & Johnson",
    "MSFT": "Microsoft Corp",
    "NKE": "Nike, Inc.",
}


@pytest.mark.parametrize(
    ("question", "item"),
    [
        ("Compare Microsoft and Apple revenue in 2025", "revenue in fiscal 2025"),
        ("Microsoft vs Apple operating margin 2025", "operating margin in fiscal 2025"),
        ("Is Microsoft's revenue higher than Apple's in 2025?", "revenue in fiscal 2025"),
        ("Which had more net income, Microsoft or Apple?", "net income"),
        ("MSFT, AAPL margin 2025", "margin in fiscal 2025"),
        ("Microsoft and Apple revenue growth 2020 to 2024", "revenue growth from 2020 to 2024"),
    ],
)
def test_the_question_for_each_company(question: str, item: str) -> None:
    assert one_at_a_time(question, COMPANIES) == [
        f"What was Microsoft Corp's {item}?",
        f"What was Apple Inc.'s {item}?",
    ]


@pytest.mark.parametrize(
    "question", ["Compare the risk factors of Nike and Adobe", "MSFT vs AAPL", "Nike and Adobe?"]
)
def test_a_comparison_without_a_known_item_has_no_choices(question: str) -> None:
    assert one_at_a_time(question, COMPANIES) == []


@pytest.mark.parametrize(
    "question",
    [
        "How does Adobe describe the competition with Microsoft?",
        "What was Adobe's revenue from Apple and Microsoft in 2024?",
        "What was Apple's revenue from Microsoft in 2025?",
        "Which products of Microsoft compete with Apple?",
        "Compare Apple's revenue in 2024 and 2025",
        "Johnson & Johnson revenue 2022",
        "Compare Nike to its competitors",
    ],
)
def test_a_question_about_one_company_is_left_alone(question: str) -> None:
    assert one_at_a_time(question, COMPANIES) is None
