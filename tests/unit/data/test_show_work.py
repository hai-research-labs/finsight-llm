from finsight.checks import calculator
from finsight.data.questions import Item, items_for
from finsight.data.show_work import show_work_answer, to_messages
from finsight.prompts import REFUSAL, SHOW_WORK_PROMPT

FACTS = {
    ("revenue", 2024): 391_035e6,
    ("revenue", 2023): 383_285e6,
    ("operating_income", 2024): 123_216e6,
}
TABLE = (
    "Consolidated Statements of Operations (in millions)\n"
    "Total net sales 391,035 383,285\nOperating income 123,216 114,301"
)


def items() -> dict[str, Item]:
    return {i.key: i for i in items_for("Apple", FACTS, 2024)}


def test_lookup_in_millions_is_a_plain_cited_figure() -> None:
    built = show_work_answer(items()["revenue"], 2024, ["Other text.", TABLE])
    assert built.answer == "Total revenue, FY2024: $391,035 million [Source 2]"


def test_lookup_in_thousands_converts_with_the_calculator() -> None:
    chunk = "Revenue (in thousands) Total net sales 391,035,000 383,285,000"
    built = show_work_answer(items()["revenue"], 2024, [chunk])
    assert built.why == "answer" and built.answer is not None
    assert "A = Total revenue, FY2024: $391,035,000 thousand [Source 1]" in built.answer
    assert built.answer.endswith("Answer: $391,035 million [Source 1]")


def test_computed_metric_labels_inputs_and_passes_the_calculator() -> None:
    built = show_work_answer(items()["operating_margin"], 2024, [TABLE])
    assert built.answer is not None
    assert built.answer.splitlines() == [
        "Inputs:",
        "A = Operating income, FY2024: $123,216 million [Source 1]",
        "B = Total revenue, FY2024: $391,035 million [Source 1]",
        "Formula: A / B * 100",
        "Answer: 31.5% [Source 1]",
    ]
    checked = calculator.check(built.answer, [TABLE])
    assert checked is not None and checked.model_was_right and not checked.ungrounded


def test_growth_uses_prior_year_label_and_brackets() -> None:
    built = show_work_answer(items()["revenue_growth"], 2024, [TABLE])
    assert built.answer is not None
    assert "B = Total revenue, FY2023: $383,285 million [Source 1]" in built.answer
    assert "Formula: ((A - B) / B) * 100" in built.answer and "Answer: 2.0%" in built.answer


def test_refusal_only_when_nothing_is_visible_and_partial_is_dropped() -> None:
    assert show_work_answer(items()["revenue"], 2024, ["No figures here."]).answer == REFUSAL
    half = show_work_answer(items()["operating_margin"], 2024, ["Operating income 123,216"])
    assert half.answer is None and half.why == "dropped_partial"


def test_messages_are_the_show_work_serving_prompt() -> None:
    msgs = to_messages("Q?", ["chunk"], "answer")
    assert msgs[0]["content"] == SHOW_WORK_PROMPT
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]


def test_a_question_whose_passages_hold_a_part_of_the_figures_is_left_out() -> None:
    chunk = "Consolidated Statements of Operations (in millions)\nOperating income 123,216 114,301"
    assert show_work_answer(items()["operating_margin"], 2024, [chunk]).why == "dropped_partial"


def test_figures_in_two_units_are_left_out() -> None:
    chunks = [
        "Statements of Operations (in millions)\nOperating income 123,216 114,301",
        "Statements of Operations (in thousands)\nTotal net sales 391,035,000 383,285,000",
    ]
    assert show_work_answer(items()["operating_margin"], 2024, chunks).why == "dropped_mixed_units"


def test_a_figure_that_is_there_without_its_name_gives_neither_answer_nor_refusal() -> None:
    built = show_work_answer(items()["revenue"], 2024, ["The total came to 391,035 this time."])
    assert built.answer is None and built.why == "dropped_unsure_refusal"
