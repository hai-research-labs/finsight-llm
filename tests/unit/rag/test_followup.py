"""A follow-up takes the company, the item and the years it leaves out from the question before."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from finsight.llm import FakeLLM
from finsight.rag.followup import complete
from finsight.schemas import AskRequest, Filters
from finsight.service import AnswerService, Passage

COMPANIES = {
    "ADBE": "Adobe Inc.",
    "MSFT": "Microsoft Corp",
    "AAPL": "Apple Inc.",
    "COST": "Costco Wholesale Corp",
}
SALES = "Adobe 2025 net sales"


@pytest.mark.parametrize(
    ("previous", "question", "expected"),
    [
        # Another year.
        ("Adobe 2026 net sales", "ok adobe 2025", "Adobe net sales in fiscal 2025"),
        (
            "What was Adobe's net income in fiscal 2025?",
            "and in 2024?",
            "What was Adobe's net income in fiscal 2024?",
        ),
        (SALES, "from 2020 to 2023", "Adobe net sales from 2020 to 2023"),
        ("Adobe FY25 revenue", "FY24", "Adobe revenue in fiscal 2024"),
        (
            "Costco revenue growth from 2020 to 2021",
            "2022?",
            "Costco revenue growth in fiscal 2022",
        ),
        # Another company.
        (SALES, "and Microsoft?", "Microsoft Corp net sales in fiscal 2025"),
        (
            "What are Apple's main risk factors?",
            "and Microsoft?",
            "What are Microsoft Corp's main risk factors?",
        ),
        # Another item.
        (SALES, "net income?", "net income for Adobe Inc. in fiscal 2025?"),
        (SALES, "net income 2024", "net income for Adobe Inc. in fiscal 2024"),
        (
            SALES,
            "What was its operating margin?",
            "What was Adobe Inc.'s operating margin in fiscal 2025?",
        ),
        (SALES, "inventory turnover", "inventory turnover for Adobe Inc. in fiscal 2025"),
        (
            "Adobe revenue from 2020 to 2022",
            "net income",
            "net income for Adobe Inc. from 2020 to 2022",
        ),
        ("adobe 2025", "net sales", "net sales for Adobe Inc. in fiscal 2025"),
        (SALES, "and microsoft net income", "microsoft net income in fiscal 2025"),
    ],
)
def test_what_is_left_out_is_taken_from_the_question_before(
    previous: str, question: str, expected: str
) -> None:
    assert complete(question, previous, COMPANIES) == expected


@pytest.mark.parametrize(
    "question",
    [
        "Tesla revenue 2025",  # a company that is not listed must not become Adobe
        "tesla net income",
        "Tesla",
        "and tesla?",
        "net income of tesla 2024",
        "Microsoft net income",  # a question of its own: no year from another company
        "Microsoft net income 2024",
        "Apple and Microsoft revenue",
        "Why did it fall?",
        "What are its main risks?",
        "Should I buy it?",
        "adobe",
        "ok",
        "thanks",
        "NOW net income",  # tickers that are ordinary words
        "SO 2024",
        "ALL revenue",
        "\u7279\u65af\u62c9 net income",  # Tesla in Chinese
        "\u0421\u0431\u0435\u0440\u0431\u0430\u043d\u043a 2024",  # Sberbank in Russian
    ],
)
def test_other_questions_are_left_as_they_are(question: str) -> None:
    assert complete(question, SALES, COMPANIES) is None


@pytest.mark.parametrize(
    "previous",
    [
        "Adobe revenue in Q3 2025",
        "Adobe revenue since 2020",
        "What was the revenue of Adobe's competitor Canva in 2025?",
        "Target and Adobe revenue 2025",
    ],
)
def test_a_new_item_needs_a_question_before_that_is_clear(previous: str) -> None:
    assert complete("net income", previous, COMPANIES) is None


@pytest.mark.parametrize("question", ["2022", "and Microsoft?"])
def test_an_open_period_is_not_exchanged(question: str) -> None:
    assert complete(question, "Adobe revenue since 2020", COMPANIES) is None


@pytest.mark.parametrize(
    "previous",
    [
        "Walmart revenue 2025",  # not listed
        "Apple and Adobe revenue 2025",
        "Apple gross margin for the year ended September 27, 2025",
    ],
)
def test_nothing_is_taken_from_an_unclear_question(previous: str) -> None:
    assert complete("2024", previous, COMPANIES) is None


class Library:
    index = SimpleNamespace(
        companies={"ADBE": "ADOBE INC."}, catalog=lambda: {"ADBE": ("ADOBE INC.", {2025})}
    )

    def __init__(self) -> None:
        self.asked: list[str] = []

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        self.asked.append(question)
        return []


def test_the_completed_question_is_searched_and_shown() -> None:
    library = Library()
    service = AnswerService(FakeLLM(), retriever=library)
    result = service.answer(AskRequest(question="and nt income?", previous="adobe 2025 net sales"))
    assert result.interpreted == "net income for Adobe Inc. in fiscal 2025?"
    assert library.asked == [result.interpreted]


def test_pasted_text_is_asked_about_as_it_is() -> None:
    request = AskRequest(
        question="net income?", previous=SALES, context="Net income was $5 million in 2025."
    )
    result = AnswerService(FakeLLM(reply="x"), retriever=Library()).answer(request)
    assert result.interpreted is None
