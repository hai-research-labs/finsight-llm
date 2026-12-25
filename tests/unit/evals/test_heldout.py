from finsight.data.questions import computed_question, direct_question
from finsight.evals.heldout import gold_text, heldout_question, question_kind


def test_kinds() -> None:
    assert question_kind("revenue") == "lookup"
    assert question_kind("operating_margin") == "calc"
    assert question_kind("days_payable_outstanding") == "multi"


def test_wording_differs_from_training_templates() -> None:
    for key in ("revenue", "total_assets"):
        assert heldout_question("Acme", key, 2024) != direct_question("Acme", key, 2024)
    q = heldout_question("Acme", "fixed_asset_turnover", 2024)
    assert q != computed_question("Acme", "fixed_asset_turnover", 2024)
    assert "is defined as: FY2024 revenue / average net PP&E between FY2023 and FY2024" in q


def test_gold_text() -> None:
    assert gold_text("revenue", (391_035e6,)) == "$391,035 million"
    assert gold_text("operating_margin", (123_216e6, 391_035e6)) == "31.5%"
    assert gold_text("current_ratio", (152_987e6, 176_392e6)) == "0.87"
