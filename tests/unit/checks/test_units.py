from finsight.checks.units import asked_unit, in_asked_unit


def test_asked_unit() -> None:
    assert asked_unit("What is FY2018 revenue for 3M? Answer in USD billions.") == "billion"
    assert asked_unit("What was capex in USD millions in FY2022?") == "million"
    assert asked_unit("What was Apple's revenue in fiscal 2026?") is None


def test_million_answer_gets_billions_added() -> None:
    answer = "Inputs:\nA = $94,827 million [Source 1]\nAnswer: $94,827 million [Source 1]"
    out = in_asked_unit("Tesla revenue FY2025 in USD billions?", answer)
    assert out.endswith("Answer: $94,827 million ($94.83 billion) [Source 1]")
    assert out.startswith("Inputs:\nA = $94,827 million [Source 1]")


def test_thousands_to_millions() -> None:
    out = in_asked_unit("in USD millions", "Answer: $1,234,567 thousand [Source 2]")
    assert out == "Answer: $1,234,567 thousand ($1,235 million) [Source 2]"


def test_same_unit_percent_or_no_unit_unchanged() -> None:
    for answer in [
        "Answer: $94,827 million [Source 1]",
        "Answer: 24.5% [Source 1]",
        "No Answer line here",
    ]:
        assert in_asked_unit("revenue in USD millions", answer) == answer
