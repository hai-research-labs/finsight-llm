import pytest

from finsight.checks.calculator import (
    CalculationError,
    check,
    evaluate,
    final_answer,
    parse,
    parse_number,
    rewrite,
)

SOURCES = [
    "Total net sales were $391,035 million in 2024.",
    "Total net sales were $383,285 million in 2023.",
]

ANSWER = """Inputs:
A = $391,035 million [Source 1]
B = $383,285 million [Source 2]
Formula: (A - B) / B * 100
Answer: 2.5% [Source 1, Source 2]"""


@pytest.mark.parametrize(
    ("text", "value"),
    [("$1,234.5 million", 1234.5), ("(56)", -56.0), ("-3.2%", -3.2), ("42", 42.0)],
)
def test_parse_number(text: str, value: float) -> None:
    assert parse_number(text) == value


def test_plain_lookup_has_no_calculation() -> None:
    assert parse("Net sales were $391,035 million. [Source 1]") is None


def test_parse_reads_operands_and_formula() -> None:
    calc = parse(ANSWER)
    assert calc is not None
    assert [(o.name, o.value, o.source) for o in calc.operands] == [
        ("A", 391035.0, 1),
        ("B", 383285.0, 2),
    ]
    assert calc.formula == "(A - B) / B * 100"
    assert calc.is_percent


def test_check_recomputes_and_flags_wrong_model_arithmetic() -> None:
    result = check(ANSWER, SOURCES)
    assert result is not None
    assert result.answer == "2.0%"
    assert not result.model_was_right
    assert result.ungrounded == ()
    assert "Answer: 2.0% [Source 1, Source 2]" in rewrite(ANSWER, result)


def test_operand_not_in_cited_source_is_ungrounded() -> None:
    wrong_source = ANSWER.replace(
        "B = $383,285 million [Source 2]", "B = $383,285 million [Source 1]"
    )
    result = check(wrong_source, SOURCES)
    assert result is not None
    assert [o.name for o in result.ungrounded] == ["B"]


def test_source_out_of_range_is_ungrounded() -> None:
    result = check(ANSWER.replace("[Source 2]\nFormula", "[Source 9]\nFormula"), SOURCES)
    assert result is not None
    assert [o.name for o in result.ungrounded] == ["B"]


@pytest.mark.parametrize(
    "formula", ["__import__('os')", "A ** 2", "max(A, B)", "A.real", "C + A", "A / (B - B)"]
)
def test_evaluate_rejects_anything_but_arithmetic(formula: str) -> None:
    with pytest.raises(CalculationError):
        evaluate(formula, {"A": 1.0, "B": 2.0})


def test_evaluate_arithmetic() -> None:
    assert evaluate("-(A + B) * 2 / 4", {"A": 1.0, "B": 3.0}) == -2.0


def test_final_answer_is_the_answer_line_of_a_calculation() -> None:
    assert final_answer(ANSWER) == "2.5% [Source 1, Source 2]"
    plain = "Net sales were $391,035 million. [Source 1]"
    assert final_answer(plain) == plain


def test_thousands_separators_and_citations_in_formula_are_accepted() -> None:
    sources = ["Gross profit was 6,773,478 thousand."]
    answer = "Inputs:\nA = 6,773,478 [Source 1]\nFormula: A / 1,000 [Source 1]\nAnswer: 6,773"
    result = check(answer, sources)
    assert result is not None
    assert result.answer == "6,773" and result.ungrounded == ()


def test_figure_typed_into_formula_must_be_in_the_sources() -> None:
    answer = "Inputs:\nA = $391,035 million [Source 1]\nFormula: (A - 380,000) / 380,000 * 100"
    result = check(answer, SOURCES)
    assert result is not None
    assert [o.name for o in result.ungrounded] == ["380000", "380000"]
    grounded = answer.replace("380,000", "383,285")
    assert check(grounded, SOURCES).ungrounded == ()  # type: ignore[union-attr]


def test_input_must_be_one_figure_not_arithmetic() -> None:
    answer = "Inputs:\nB = (1,656,323 + 2,083,908) / 2 [Source 1]\nFormula: B\nAnswer: 1"
    with pytest.raises(CalculationError, match="single figure"):
        parse(answer)


def test_descriptive_input_names_are_allowed() -> None:
    answer = "Inputs:\nRevenue = $391,035 million [Source 1]\nFormula: Revenue / 1000\nAnswer: 391"
    result = check(answer, SOURCES)
    assert result is not None and result.answer == "391"


def test_labelled_input_reads_the_figure_after_the_colon() -> None:
    answer = (
        "Inputs:\nA = Total net sales, FY2024: $391,035 million [Source 1]\n"
        "B = Total net sales, FY2023: $383,285 million [Source 2]\n"
        "Formula: (A - B) / B * 100\nAnswer: 2.0%"
    )
    result = check(answer, SOURCES)
    assert result is not None
    first = result.calculation.operands[0]
    assert (first.label, first.value) == ("Total net sales, FY2024", 391035.0)
    assert result.answer == "2.0%" and result.ungrounded == ()


def test_input_citing_several_sources_and_formula_using_labels() -> None:
    answer = (
        "Inputs:\nA = Net income, 2024: $93,736 million [Source 1]\n"
        "B = Total net sales, 2024: $391,035 million [Source 1, Source 2]\n"
        "Formula: Net income / Total net sales * 100\nAnswer: 24%"
    )
    sources = ["Net income was $93,736 million.", "Total net sales were $391,035 million."]
    result = check(answer, sources)
    assert result is not None
    assert result.calculation.formula == "A / B * 100"
    assert result.calculation.operands[1].sources == (1, 2)
    assert result.answer == "24.0%" and result.ungrounded == ()
    assert rewrite(answer, result).endswith("Answer: 24.0% [Source 1, Source 2]")


def test_rewrite_keeps_the_models_units() -> None:
    answer = (
        "Inputs:\nA = 6,773,478 [Source 1]\nFormula: A / 1000\nAnswer: $6.77 million [Source 1]"
    )
    result = check(answer, ["Gross profit 6,773,478"])
    assert result is not None
    assert rewrite(answer, result).endswith("Answer: $6,773.48 million [Source 1]")


MARGIN_SOURCE = "Net Revenue | 86,392\nOperating Profit | 11,512"


def _margin(formula: str, answer: str, a: str = "$11,512 million") -> str:
    return (
        f"Inputs:\nA = Operating income, 2022: {a} [Source 1]\n"
        "B = Total revenue, 2022: $86,392 million [Source 1]\n"
        f"Formula: {formula}\nAnswer: {answer} [Source 1]"
    )


@pytest.mark.parametrize("answer", ["0.13%", "13.33%", "0.13 percent", "13.33 per cent"])
def test_a_ratio_answered_in_percent_is_multiplied_by_100(answer: str) -> None:
    # Live answer to "pepsico operating margin 2022": the factor was missing.
    text = _margin("A / B", answer)
    checked = check(text, [MARGIN_SOURCE])
    assert checked is not None
    assert checked.answer == "13.33%"
    assert checked.model_was_right is answer.startswith("13.33")
    shown = rewrite(text, checked)
    assert "Formula: A / B * 100\n" in shown
    assert "Answer: 13.33% [" in shown
    assert shown.endswith("Answer: 13.33% [Source 1]")


def test_growth_without_the_factor_100() -> None:
    checked = check(_margin("(A - B) / B + 0 * A / B", "-0.87%"), [MARGIN_SOURCE])
    assert checked is not None
    assert checked.calculation.formula.endswith(") * 100")
    assert checked.value == pytest.approx(100 * (11512 - 86392) / 86392)


@pytest.mark.parametrize(
    ("formula", "answer", "a", "expected"),
    [
        ("A / B * 100", "13.33%", "$11,512 million", "13.33%"),  # already there
        ("100 * A / B", "13.33%", "$11,512 million", "13.33%"),
        ("A / B", "0.13", "$11,512 million", "0.13"),  # a ratio, not a percentage
        ("A - B", "1.0%", "$11,512 million", "-74,880.0%"),  # not a ratio
        ("A / B", "0.13%", "11,512%", "0.13%"),  # an input is a percentage already
    ],
)
def test_other_formulas_keep_their_scale(formula: str, answer: str, a: str, expected: str) -> None:
    text = _margin(formula, answer, a)
    checked = check(text, [MARGIN_SOURCE])
    assert checked is not None
    assert checked.answer == expected
    assert f"Formula: {formula}\n" in rewrite(text, checked)


def test_a_calculation_cut_off_before_its_result_is_not_an_answer() -> None:
    # Walmart's three-year EBITDA margin on FinanceBench: the model ran out of room.
    cut = "Inputs:\nOperating income, FY2020: $20,568 million [Source 1]\n\nEBITDA, FY20"
    with pytest.raises(CalculationError, match="not finished"):
        parse(cut)
    assert parse("Inputs:\nNet income: $5 million [Source 1]\nAnswer: $5 million") is None


def _calculation(inputs: str, formula: str, answer: str) -> str:
    return f"Inputs:\n{inputs}\nFormula: {formula}\nAnswer: {answer} [Source 1]"


@pytest.mark.parametrize(
    ("a", "b", "formula", "answer", "shown"),
    [
        # A ratio does not depend on the unit, once both inputs have the same one.
        ("$300 million", "$1.2 billion", "A / B * 100", "25.0%", "25.0%"),
        ("$300 million", "$1.2 billion", "A / B", "25%", "25.0%"),
        ("$9,774.0 million", "$745,964 thousand", "A / B", "13.10", "13.10"),
        ("$(300) million", "$1.2 billion", "A / B * 100", "-25.0%", "-25.0%"),
        ("$4,997 million", "15,408 thousand shares", "A / B", "$324.31", "$324.31"),
        # An amount is given in the unit the model wrote after its answer.
        ("$300 million", "$1.2 billion", "A + B", "$1,500 million", "$1,500 million"),
        ("$300 million", "$1.2 billion", "A + B", "$1.5 billion", "$1.5 billion"),
        ("$24,873 million", "$16,135 million", "A - B", "$8.74 billion", "$8.74 billion"),
        ("$24,873 million", "21%", "A * B / 100", "$5.22 billion", "$5.22 billion"),
        # The formula changes the unit itself, or no unit is written: left as it is.
        ("$24,873 million", "$16,135 million", "(A - B) / 1000", "$8.74 billion", "$8.74 billion"),
        ("$4,997 million", "15,408 million shares", "A / B", "$0.32", "$0.32"),
        ("$4,997 million", "2,000 shares", "A / B", "$2.50 million", "$2.50 million"),
        ("$4,997 million", "$2.50 per share", "A / B", "1,999 million", "1,999 million"),
    ],
)
def test_inputs_are_brought_to_one_unit(
    a: str, b: str, formula: str, answer: str, shown: str
) -> None:
    text = _calculation(f"A = {a} [Source 1]\nB = {b} [Source 1]", formula, answer)
    result = check(text, [f"{a} {b}"])
    assert result is not None and result.ungrounded == ()
    assert rewrite(text, result).endswith(f"Answer: {shown} [Source 1]")


@pytest.mark.parametrize(
    ("a", "b", "formula", "answer"),
    [
        ("$300 million", "$1.2 billion", "A + B", "1,500"),  # an answer in which unit?
        ("$300 million", "$1.2 billion", "A + B / 1000", "$1.5 billion"),
        ("$300 million", "$1.2 billion", "A * B", "$360 million"),
        ("$300 million", "1,200", "A + B", "$1.5 billion"),  # the second input has no unit
        ("$300 million", "$1.2", "A / B * 100", "25.0%"),
        ("$300 million", "$1.2 trillion", "A / B * 100", "0.0%"),
        ("$300 million", "$1.2B", "A / B * 100", "25.0%"),
        ("$300M", "$1.2B", "A / B * 100", "25.0%"),
        ("300 million", "1.2 bn", "A / B * 100", "25.0%"),
    ],
)
def test_no_result_when_the_unit_is_not_clear(a: str, b: str, formula: str, answer: str) -> None:
    text = _calculation(f"A = {a} [Source 1]\nB = {b} [Source 1]", formula, answer)
    with pytest.raises(CalculationError, match="unit"):
        check(text, [])


def test_an_input_the_formula_does_not_use_has_no_say_in_the_unit() -> None:
    inputs = "A = $5,430,629 thousand [Source 1]\nB = $7,054.2 million [Source 1]"
    result = check(_calculation(inputs, "A / 1000", "$5,431 million"), [])
    assert result is not None and result.answer == "5,431"


def test_inputs_without_letters() -> None:
    text = _calculation(
        "Net income, FY2026: $10,088 million [Source 1]\n"
        "Net income per share, FY2026: $12.50 [Source 1]\n"
        "Total revenue, FY2026: $34,446 million [Source 1]",
        "Net income / Total revenue * 100",
        "29.2%",
    )
    result = check(text, ["10,088 | 12.50 | 34,446"])
    assert result is not None
    assert [o.label for o in result.calculation.operands] == [
        "Net income, FY2026",
        "Net income per share, FY2026",
        "Total revenue, FY2026",
    ]
    assert result.calculation.formula == "A / C * 100"
    assert (result.answer, result.ungrounded) == ("29.3%", ())
    wrong = check(text, ["10,088 | 12.50 | 34,447"])  # they must be in the source as well
    assert wrong is not None and [o.name for o in wrong.ungrounded] == ["C"]


@pytest.mark.parametrize("letters", [("A = ", "B = "), ("", "")])
def test_one_item_of_two_years_needs_its_year_in_the_formula(letters: tuple[str, str]) -> None:
    a, b = letters
    inputs = (
        f"{a}Revenue, FY2026: $120 million [Source 1]\n{b}Revenue, FY2025: $100 million [Source 1]"
    )
    growth = "(Revenue, FY2026 - Revenue, FY2025) / Revenue, FY2025 * 100"
    result = check(_calculation(inputs, growth, "20.0%"), ["120 | 100"])
    assert result is not None and result.answer == "20.0%"
    with pytest.raises(CalculationError, match="more than one input"):
        check(_calculation(inputs, "(Revenue - Revenue) / Revenue * 100", "20.0%"), [])


def test_a_name_that_is_only_part_of_an_input_is_not_read() -> None:
    inputs = "Net income, FY2026: $88 million [Source 1]\nRevenue, FY2026: $340 million [Source 1]"
    with pytest.raises(CalculationError):
        check(_calculation(inputs, "Net income per share / Revenue", "0.26"), [])
