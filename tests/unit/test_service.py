from collections.abc import Sequence
from types import SimpleNamespace

import pytest

from finsight.llm import FakeLLM
from finsight.prompts import REFUSAL, Message
from finsight.schemas import AskRequest, Filters
from finsight.service import AnswerService, Passage, split_context

CTX = "Total net sales were $383,285 million in 2023.\n\nWe had about 161,000 employees."


def ask(service: AnswerService, question: str, context: str | None = CTX) -> dict[str, object]:
    return service.answer(AskRequest(question=question, context=context)).model_dump()


def test_happy_path_returns_answer_with_citation() -> None:
    llm = FakeLLM()
    out = ask(AnswerService(llm=llm), "What were total net sales in 2023?")
    assert out["refused"] is False
    assert out["answer"] == "Total net sales were $383,285 million in 2023. [Source 1]"
    citations = out["citations"]
    assert isinstance(citations, list) and citations[0]["tag"] == "Source 1"
    assert out["model"] == "fake"
    assert len(llm.calls) == 1


def test_input_guardrail_skips_the_model() -> None:
    llm = FakeLLM()
    out = ask(AnswerService(llm=llm), "Should I buy Apple stock?")
    assert out["refused"] is True and out["reason"] == "investment_advice"
    assert llm.calls == []


def test_no_sources_refused_without_calling_model() -> None:
    llm = FakeLLM()
    out = ask(AnswerService(llm=llm), "What was revenue in 2023?", context=None)
    assert out["reason"] == "no_sources"
    assert llm.calls == []


def test_misspelt_company_is_offered_but_never_filled_in() -> None:
    class StubRetriever:
        index = SimpleNamespace(companies={"BA": "BOEING CO", "AAPL": "Apple Inc."})

        def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
            return []

    llm = FakeLLM()
    service = AnswerService(llm=llm, retriever=StubRetriever())
    result = service.answer(AskRequest(question="oeing's net income 2022"))
    assert result.refused and result.reason == "no_sources"
    assert result.suggestions == ["Boeing's net income 2022"]
    # The company is known here, so nothing is offered.
    assert service.answer(AskRequest(question="Boeing's net income 2022")).suggestions == []
    assert llm.calls == []


class AdobeRetriever:
    index = SimpleNamespace(
        companies={"ADBE": "ADOBE INC."},
        catalog=lambda: {"ADBE": ("ADOBE INC.", {2017, 2022})},
    )

    def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
        return []


def test_impossible_year_asks_which_one_without_calling_the_model() -> None:
    llm = FakeLLM()
    service = AnswerService(llm=llm, retriever=AdobeRetriever())
    result = service.answer(AskRequest(question="adobe nt incme 2918"))
    assert result.reason == "wrong_year"
    assert result.suggestions == [f"adobe net income {y}" for y in (2018, 2022, 2017)]
    assert llm.calls == []


@pytest.mark.parametrize(
    "question",
    [
        "How many of Adobe's 1200 in backlog were cancelled?",
        "How many employees over 2500 at Adobe in 2022?",
        "Was Adobe founded in 1849?",
        "What notes of Adobe are due 2105?",
    ],
)
def test_other_four_digit_numbers_are_not_taken_for_a_wrong_year(question: str) -> None:
    service = AnswerService(llm=FakeLLM(), retriever=AdobeRetriever())
    assert service.answer(AskRequest(question=question)).reason == "no_sources"


@pytest.mark.parametrize(
    ("question", "when", "message"),
    [
        ("adob 2025", " in fiscal 2025", " in fiscal 2025"),  # misspelt
        ("ok adobe 2025", " in fiscal 2025", " in fiscal 2025"),
        ("What about Adobe?", " in fiscal 2022", ""),  # no year: the latest report held
        ("adobe annual report FY2017", " in fiscal 2017", " in fiscal 2017"),
        ("adobe 2015 to 2017", " from 2015 to 2017", " from 2015 to 2017"),
    ],
)
def test_a_company_alone_asks_what_to_look_up(question: str, when: str, message: str) -> None:
    llm = FakeLLM()
    result = AnswerService(llm=llm, retriever=AdobeRetriever()).answer(
        AskRequest(question=question)
    )
    assert result.reason == "no_item" and result.verification is None
    assert result.answer == f"What would you like to know about Adobe Inc.{message}?"
    assert result.suggestions[0] == f"What was Adobe Inc.'s total revenue{when}?"
    assert len(result.suggestions) == 3 and llm.calls == []


@pytest.mark.parametrize(
    "question",
    [
        "What does Adobe do?",
        "How did Adobe do in 2022?",
        "Who runs Adobe?",
        "Adobe employees 2022",
        "Adobe risks",
        "Is Adobe profitable?",
        "Adobe 2025 \u6536\u5165",  # "revenue" in Chinese
        "How to adobe 2022?",
        "2022",
    ],
)
def test_a_question_about_a_company_is_not_asked_back(question: str) -> None:
    service = AnswerService(llm=FakeLLM(), retriever=AdobeRetriever())
    assert service.answer(AskRequest(question=question)).reason == "no_sources"


def test_a_question_typed_on_a_phone_is_read_like_any_other() -> None:
    assert AskRequest(question="Adobe\u2019s revenue").question == "Adobe's revenue"


def test_hallucinated_number_is_replaced_by_refusal() -> None:
    llm = FakeLLM(reply="Net sales were $999 million. [Source 1]")
    out = ask(AnswerService(llm=llm), "What were total net sales?")
    assert out["refused"] is True
    assert out["reason"] == "ungrounded_numbers"
    assert out["answer"] == REFUSAL
    assert out["citations"] == []


def test_eval_mode_keeps_raw_answer_but_reports_reason() -> None:
    llm = FakeLLM(reply="Net sales were $999 million. [Source 1]")
    service = AnswerService(llm=llm, enforce_output_checks=False)
    out = ask(service, "What were total net sales?")
    assert out["answer"] == "Net sales were $999 million. [Source 1]"
    assert out["reason"] == "ungrounded_numbers"


def test_retriever_passages_are_used() -> None:
    class StubRetriever:
        def retrieve(self, question: str, filters: Filters | None) -> list[Passage]:
            return [Passage(text="Revenue was $5 billion in fiscal 2024.", source="X 10-K 2024")]

    def reply(messages: Sequence[Message]) -> str:
        assert "Revenue was $5 billion" in messages[-1]["content"]
        return "Revenue was $5 billion. [Source 1]"

    service = AnswerService(llm=FakeLLM(reply=reply), retriever=StubRetriever())
    out = ask(service, "What was revenue in fiscal 2024?", context=None)
    citations = out["citations"]
    assert isinstance(citations, list) and citations[0]["source"] == "X 10-K 2024"


def test_split_context_on_blank_lines_and_caps_count() -> None:
    assert [p.text for p in split_context("a\n\n\nb\r\n\r\nc")] == ["a", "b", "c"]
    many = "\n\n".join(str(i) for i in range(10))
    parts = split_context(many, max_passages=3)
    assert len(parts) == 3 and parts[-1].text == "2\n3\n4\n5\n6\n7\n8\n9"


def test_uncited_figures_are_attributed_to_the_source_that_holds_them() -> None:
    llm = FakeLLM(reply="The company had about 161,000 employees in 2023.")
    out = ask(AnswerService(llm=llm), "How many employees did the company have?")
    assert out["refused"] is False
    assert str(out["answer"]).endswith("[Source 2]")


def test_attribution_never_rescues_an_invented_figure() -> None:
    llm = FakeLLM(reply="The company had about 250,000 employees.")
    out = ask(AnswerService(llm=llm), "How many employees did the company have?")
    assert out["refused"] is True and out["reason"] == "missing_citation"


# ---- show your work: the calculator computes, the guardrails check the inputs

TWO_YEARS = (
    "Total net sales were $391,035 million in 2024.\n\n"
    "Total net sales were $383,285 million in 2023."
)

SHOW_WORK = """Inputs:
A = $391,035 million [Source 1]
B = $383,285 million [Source 2]
Formula: (A - B) / B * 100
Answer: 2.5% [Source 1, Source 2]"""


def test_show_work_prompt_is_sent_when_configured() -> None:
    llm = FakeLLM()
    ask(AnswerService(llm=llm, answer_format="show_work"), "What were total net sales?")
    assert "Formula:" in llm.calls[0][0]["content"]


def test_calculator_replaces_the_models_arithmetic() -> None:
    service = AnswerService(llm=FakeLLM(reply=SHOW_WORK), answer_format="show_work")
    out = ask(service, "By what percent did net sales grow?", context=TWO_YEARS)
    assert out["refused"] is False
    assert isinstance(out["answer"], str)
    assert out["answer"].endswith("Answer: 2.0% [Source 1, Source 2]")
    calc = out["calculation"]
    assert isinstance(calc, dict)
    assert calc["result"] == "2.0%" and calc["model_was_right"] is False
    citations = out["citations"]
    assert isinstance(citations, list)
    assert [c["tag"] for c in citations] == ["Source 1", "Source 2"]


def test_input_missing_from_its_cited_source_is_blocked() -> None:
    reply = SHOW_WORK.replace("B = $383,285 million [Source 2]", "B = $380,000 million [Source 2]")
    service = AnswerService(llm=FakeLLM(reply=reply), answer_format="show_work")
    out = ask(service, "By what percent did net sales grow?", context=TWO_YEARS)
    assert out["refused"] is True and out["reason"] == "ungrounded_inputs"
    assert out["answer"] == REFUSAL


def test_unparseable_formula_is_blocked() -> None:
    reply = SHOW_WORK.replace("(A - B) / B * 100", "growth of A over B")
    service = AnswerService(llm=FakeLLM(reply=reply), answer_format="show_work")
    out = ask(service, "By what percent did net sales grow?", context=TWO_YEARS)
    assert out["reason"] == "bad_calculation"


def test_plain_lookup_still_uses_the_normal_checks_in_show_work_mode() -> None:
    service = AnswerService(llm=FakeLLM(), answer_format="show_work")
    out = ask(service, "What were total net sales in 2023?")
    assert out["refused"] is False and out["calculation"] is None


def test_repeated_question_is_answered_from_the_cache() -> None:
    llm = FakeLLM()
    service = AnswerService(llm=llm, cache_size=2)
    first = service.answer(AskRequest(question="What were total net sales in 2023?", context=CTX))
    again = service.answer(AskRequest(question="  what were TOTAL net sales in 2023 ", context=CTX))
    assert len(llm.calls) == 1
    assert again.cached is True and first.cached is False
    assert again.answer == first.answer and again.citations == first.citations
    assert again.request_id != first.request_id


def test_cache_is_bounded_and_off_by_default() -> None:
    llm = FakeLLM()
    service = AnswerService(llm=llm, cache_size=1)
    for q in (
        "What were net sales in 2023?",
        "How many employees?",
        "What were net sales in 2023?",
    ):
        service.answer(AskRequest(question=q, context=CTX))
    assert len(llm.calls) == 3  # the first answer was evicted by the second

    llm = FakeLLM()
    plain = AnswerService(llm=llm)
    for _ in range(2):
        plain.answer(AskRequest(question="What were net sales in 2023?", context=CTX))
    assert len(llm.calls) == 2


def test_refusals_before_the_model_are_not_cached_and_report_no_steps() -> None:
    steps: list[str] = []
    service = AnswerService(llm=FakeLLM(), cache_size=4)
    out = service.answer(
        AskRequest(question="Should I buy Apple stock?", context=CTX),
        on_step=lambda key, text: steps.append(key),
    )
    assert out.refused and steps == []
    assert len(service._cache) == 0


def test_steps_are_reported_in_order() -> None:
    steps: list[tuple[str, str]] = []
    AnswerService(llm=FakeLLM()).answer(
        AskRequest(question="What were total net sales in 2023?", context=CTX),
        on_step=lambda key, text: steps.append((key, text)),
    )
    assert [k for k, _ in steps] == ["search", "generate", "verify"]
    assert steps[1][1] == "Writing the answer"


def test_spelling_is_corrected_and_reported() -> None:
    llm = FakeLLM()
    result = AnswerService(llm=llm).answer(
        AskRequest(question="What were total net sles in 2023?", context=CTX)
    )
    assert result.interpreted == "What were total net sales in 2023?"


def test_a_comparison_of_companies_is_offered_one_by_one_without_the_model() -> None:
    llm = FakeLLM(reply="should not be asked")
    index = SimpleNamespace(companies={"AAPL": "Apple Inc.", "BA": "BOEING CO"}, chunks=[])
    service = AnswerService(llm, retriever=SimpleNamespace(index=index))
    result = service.answer(AskRequest(question="Compare Boeing and Apple revenue in 2022"))
    assert result.refused and result.reason == "several_companies" and not llm.calls
    assert result.suggestions == [
        "What was Boeing Co's revenue in fiscal 2022?",
        "What was Apple Inc.'s revenue in fiscal 2022?",
    ]


def test_ambiguous_margin_asks_which_one_without_calling_the_model() -> None:
    llm = FakeLLM()
    result = AnswerService(llm=llm).answer(
        AskRequest(question="What is apples Marin % in 2023?", context=CTX)
    )
    assert result.refused and result.reason == "ambiguous"
    assert result.interpreted == "What is apples margin % in 2023?"
    assert result.suggestions[0] == "What is apples gross margin % in 2023?"
    assert llm.calls == []


def test_display_name_puts_edgar_names_in_normal_case() -> None:
    from finsight.service import display_name

    assert (
        display_name("AMERICAN WATER WORKS COMPANY, INC.") == "American Water Works Company, Inc."
    )
    assert display_name("CVS HEALTH CORP") == "CVS Health Corp"
    assert display_name("3M CO") == "3M Co"
    assert display_name("MICROSOFT CORP /WA/") == "Microsoft Corp"
    assert display_name("Walmart Inc.") == "Walmart Inc."


def test_an_answer_for_another_year_than_asked_is_withheld() -> None:
    context = "Total revenue | 2022: 13,127 | 2021: 9,680 (in millions)"
    llm = FakeLLM(
        "Total revenue, 2022: $13,127 million [Source 1]\n"
        "Total revenue, 2021: $9,680 million [Source 1]"
    )
    asked = AskRequest(question="What was total revenue in 2001 and 2022?", context=context)
    result = AnswerService(llm).answer(asked)
    assert (result.refused, result.reason) == (True, "other_year")
    assert result.verification == "withheld"
    assert "no figure for 2001" in result.answer and "9,680" not in result.answer
    right = AskRequest(question="What was total revenue in 2021 and 2022?", context=context)
    assert not AnswerService(llm).answer(right).refused


def test_an_answer_names_the_years_it_leaves_out() -> None:
    context = "Casino revenue | 2022: 5,734 | 2021: 5,362 (in millions)"
    llm = FakeLLM(
        "Casino revenue, 2022: $5,734 million [Source 1]\n"
        "Casino revenue, 2021: $5,362 million [Source 1]"
    )
    asked = AskRequest(question="Casino revenue from 2019 to 2022?", context=context)
    result = AnswerService(llm).answer(asked)
    assert not result.refused
    assert result.answer.endswith("I found no figure for 2019 and 2020 in the reports I read.")
    covered = AskRequest(question="Casino revenue in 2021 and 2022?", context=context)
    assert "no figure" not in AnswerService(llm).answer(covered).answer
