"""A follow-up takes the company, the item and the years it leaves out from the question before."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from finsight.llm import FakeLLM
from finsight.rag.followup import carried, complete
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
        # Another first year for a change, or for a row of years.
        (
            "Adobe revenue growth in 2025",
            "from 2020?",
            "Adobe revenue growth from 2020 to 2025",
        ),
        (
            "Adobe revenue growth from 2024 to 2025",
            "net income growth from the previous year",
            "net income growth for Adobe Inc. from 2024 to 2025",
        ),
        (
            "Adobe revenue growth from 2024 to 2025",
            "and the year before?",
            "Adobe revenue growth in fiscal 2024",
        ),
        ("Adobe revenue from 2020 to 2025", "from 2018?", "Adobe revenue from 2018 to 2025"),
        ("Adobe revenue in 2025", "from 2020?", "Adobe revenue in fiscal 2020"),
        (
            "Adobe revenue in 2025",
            "did it grow from the previous year?",
            "revenue growth for Adobe Inc. from 2024 to 2025?",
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
        # A short name for the item.
        (
            "adobe 2017 and 2025 net income",
            "2020 income?",
            "net income for Adobe Inc. in fiscal 2020?",
        ),
        (SALES, "income in 2020", "net income for Adobe Inc. in fiscal 2020"),
        (
            "Adobe operating income 2025",
            "2020 profit",
            "operating income for Adobe Inc. in fiscal 2020",
        ),
        ("Adobe gross margin 2025", "2020 margin", "gross margin for Adobe Inc. in fiscal 2020"),
        (SALES, "margin?", "margin for Adobe Inc. in fiscal 2025?"),  # the page asks which one
        (SALES, "2024 growth", "revenue growth for Adobe Inc. in fiscal 2024"),
        (
            "Adobe free cash flow 2025",
            "cash flow 2020",
            "free cash flow for Adobe Inc. in fiscal 2020",
        ),
        (SALES, "what about microsoft's income?", "microsoft's net income in fiscal 2025?"),
        # The same item again, in a sentence.
        (SALES, "what was it in 2020?", "Adobe net sales in fiscal 2020"),
        (SALES, "no, i meant 2020", "Adobe net sales in fiscal 2020"),
        (SALES, "same for Microsoft", "Microsoft Corp net sales in fiscal 2025"),
        (SALES, "and the year before?", "Adobe net sales in fiscal 2024"),
        (SALES, "next year", "Adobe net sales in fiscal 2026"),
        (SALES, "net income the previous year", "net income for Adobe Inc. in fiscal 2024"),
        # The year before is what the question's own year is compared with.
        (SALES, "growth from the previous year", "revenue growth for Adobe Inc. from 2024 to 2025"),
        (SALES, "growth over the prior year?", "revenue growth for Adobe Inc. from 2024 to 2025?"),
        (SALES, "growth compared to 2020", "revenue growth for Adobe Inc. from 2020 to 2025"),
        (SALES, "growth in the previous year", "revenue growth for Adobe Inc. in fiscal 2024"),
        # After a question that a follow-up became.
        (
            "margin for Adobe Inc. in fiscal 2025?",
            "net margin",
            "net margin for Adobe Inc. in fiscal 2025",
        ),
        (
            "debt for Adobe Inc. in fiscal 2021",
            "net income?",
            "net income for Adobe Inc. in fiscal 2021?",
        ),
        # An item that is not in the SEC data.
        (SALES, "eps 2020", "eps for Adobe Inc. in fiscal 2020"),
        (SALES, "What are its main risks?", "What are Adobe Inc.'s main risks in fiscal 2025?"),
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
        "Capital One revenue 2024",  # names made of ordinary words
        "Growth Capital income",
        "Target income 2024",
        "gross 2020",
        "revenue compared to last quarter",
        "net income over the previous year",  # a change, not one year
        "sales versus 2024",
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


def test_the_year_before_several_years_is_not_guessed() -> None:
    assert complete("and the year before?", "Adobe revenue in 2017 and 2025", COMPANIES) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Microsoft revenue 2024", "Microsoft revenue 2024"),
        ("why did it fall?", SALES),  # a remark: the next question is still about Adobe
        ("thanks", SALES),
        ("and before?", SALES),
        ("should i buy it?", SALES),
        ("Tesla revenue 2025", "Tesla revenue 2025"),  # "2024?" must not mean Adobe after this
        ("why did tesla fall?", "why did tesla fall?"),
        ("Growth Capital revenue 2025", "Growth Capital revenue 2025"),
        ("ALL revenue", "ALL revenue"),
        ("\u7279\u65af\u62c9", "\u7279\u65af\u62c9"),
    ],
)
def test_a_remark_does_not_end_what_was_before(question: str, expected: str) -> None:
    assert carried(question, SALES, COMPANIES) == expected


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
    assert library.asked == [result.interpreted] == [result.carried]


def test_a_chat_goes_on_after_a_question_that_was_not_understood() -> None:
    service = AnswerService(FakeLLM(), retriever=Library())
    chat = None
    for question in ("adobe 2025 net sales", "why did it fall?", "2024 income?"):
        result = service.answer(AskRequest(question=question, previous=chat))
        chat = result.carried
    assert chat == "net income for Adobe Inc. in fiscal 2024?"


def test_pasted_text_is_asked_about_as_it_is() -> None:
    request = AskRequest(
        question="net income?", previous=SALES, context="Net income was $5 million in 2025."
    )
    result = AnswerService(FakeLLM(reply="x"), retriever=Library()).answer(request)
    assert result.interpreted is None
    assert result.carried is None
