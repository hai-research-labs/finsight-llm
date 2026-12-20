from collections.abc import Sequence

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
