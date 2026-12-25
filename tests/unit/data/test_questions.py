from __future__ import annotations

from finsight.data.questions import (
    Item,
    answer_for,
    find_value,
    items_for,
    missing_operands,
    text_forms,
    to_messages,
)
from finsight.prompts import REFUSAL
from finsight.sec.facts import select_facts

ACCN = "0000320193-24-000123"


def fact(val: float, end: str, start: str | None = None, accn: str = ACCN) -> dict[str, object]:
    row: dict[str, object] = {"val": val, "end": end, "accn": accn, "form": "10-K"}
    if start:
        row["start"] = start
    return row


COMPANYFACTS = {
    "facts": {
        "us-gaap": {
            "Revenues": {"units": {"USD": [
                fact(391_035e6, "2024-09-28", "2023-10-01"),
                fact(383_285e6, "2023-09-30", "2022-09-25"),
                fact(94_930e6, "2024-09-28", "2024-06-30"),  # a quarter: ignored
                fact(1e9, "2024-09-28", "2023-10-01", accn="other"),  # other filing: ignored
            ]}},
            "OperatingIncomeLoss": {"units": {"USD": [
                fact(123_216e6, "2024-09-28", "2023-10-01"),
            ]}},
            "Assets": {"units": {"USD": [fact(364_980e6, "2024-09-28")]}},
        }
    }
}  # fmt: skip

TABLE = (
    "CONSOLIDATED STATEMENTS OF OPERATIONS (in millions)\n"
    "Total net sales $ 391,035 $ 383,285\nOperating income 123,216 114,301"
)
PROSE = "We design smartphones. Our people are our strength."


def test_select_facts_keeps_annual_values_of_this_filing() -> None:
    facts = select_facts(COMPANYFACTS, ACCN)
    assert facts[("revenue", 2024)] == 391_035e6
    assert facts[("revenue", 2023)] == 383_285e6
    assert facts[("operating_income", 2024)] == 123_216e6
    assert facts[("total_assets", 2024)] == 364_980e6
    assert ("operating_income", 2023) not in facts


def test_text_forms_millions_and_thousands() -> None:
    assert text_forms(391_035e6) == [("391,035", "million"), ("391,035,000", "thousand")]
    assert text_forms(12_345_000) == [("12,345", "thousand")]  # 12.345 million: not exact
    assert text_forms(5e6) == [("5,000", "thousand")]  # "5" alone is too short to trust


def test_find_value_needs_number_and_metric_word() -> None:
    found = find_value([PROSE, TABLE], 391_035e6, ("net sales",))
    assert found is not None and (found.source, found.shown) == (2, "391,035")
    assert find_value([TABLE], 391_035e6, ("inventory",)) is None
    assert find_value(["net sales were 1,391,035"], 391_035e6, ("net sales",)) is None


def test_direct_answer_cites_the_chunk_with_the_number() -> None:
    items = {i.key: i for i in items_for("Apple", select_facts(COMPANYFACTS, ACCN), 2024)}
    answer = answer_for(items["revenue"], [PROSE, TABLE])
    assert answer == "Total revenue was $391,035 million. [Source 2]"


def test_computed_answer_shows_the_calculation() -> None:
    items = {i.key: i for i in items_for("Apple", select_facts(COMPANYFACTS, ACCN), 2024)}
    margin = answer_for(items["operating_margin"], [TABLE])
    assert margin is not None
    assert "123,216 / 391,035" in margin and "31.5%" in margin and margin.endswith("[Source 1]")
    growth = answer_for(items["revenue_growth"], [PROSE, TABLE])
    assert growth is not None and "2.0%" in growth and "[Source 2]" in growth


def test_refusal_only_when_no_operand_is_visible() -> None:
    items = {i.key: i for i in items_for("Apple", select_facts(COMPANYFACTS, ACCN), 2024)}
    assert answer_for(items["revenue"], [PROSE]) == REFUSAL
    half = "Operating income 123,216"  # margin needs revenue too: drop, not refuse
    assert answer_for(items["operating_margin"], [half]) is None
    # the number is there but in another form or without the metric word: drop, not refuse
    assert answer_for(items["revenue"], ["Apple had $391.0 billion of sales."]) is None
    assert answer_for(items["revenue"], ["Fiscal 2024 | 391,035 | 383,285"]) is None


def test_messages_use_the_serving_prompt() -> None:
    msgs = to_messages("Q?", ["chunk one", "chunk two"], "A [Source 1]")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "[Source 2]\nchunk two" in msgs[1]["content"]


def test_two_year_average_metric_shows_every_operand() -> None:
    facts = {
        ("revenue", 2024): 391_035e6,
        ("ppe", 2024): 45_680e6,
        ("ppe", 2023): 43_715e6,
    }
    items = {i.key: i for i in items_for("Apple", facts, 2024)}
    assert "ppe" not in items  # operand only: never asked as a lookup question
    item = items["fixed_asset_turnover"]
    assert "between FY2023 and FY2024" in item.question
    balance = "Property, plant and equipment, net 45,680 43,715"
    answer = answer_for(item, [TABLE, balance])
    assert answer is not None
    assert "391,035 / ((45,680 + 43,715) / 2)" in answer
    assert "= 8.75." in answer and answer.endswith("[Source 1] [Source 2]")


def test_a_calculation_with_part_of_its_figures_names_the_missing_ones() -> None:
    margin = Item(
        "operating_margin", "", (123_216e6, 391_035e6), (("operating income",), ("net sales",))
    )
    assert missing_operands(margin, 2024, [TABLE]) == []
    assert missing_operands(margin, 2024, [PROSE]) == []  # all are missing: a plain refusal
    only_sales = "Total net sales $ 391,035 $ 383,285"
    assert missing_operands(margin, 2024, [only_sales]) == ["operating income, FY2024"]
    # Printed in another form: not certain that it is missing.
    rounded = only_sales + " and earnings of $123.2 billion"
    assert missing_operands(margin, 2024, [rounded]) == []
