import pytest

from finsight.data.companies import TRAIN_TICKERS
from finsight.evals.wording import (
    ALL_WORDINGS,
    ITEMS,
    NAMES,
    WORDINGS,
    Fact,
    filings_to_test,
    outcome,
    pick_facts,
    question,
    states,
    summarize,
    value_of,
)
from finsight.rag.normalize import clarify_margin
from finsight.rag.retriever import detect_tickers, detect_year
from finsight.sec.facts import COMPUTED, METRICS

REVENUE = Fact("COST", 2021, "revenue", 195_929e6)
GROWTH = Fact("COST", 2021, "revenue_growth", 17.49)
FACTS = {
    ("revenue", 2021): 195_929e6,
    ("revenue", 2020): 166_761e6,
    ("net_income", 2021): 5_007e6,
}


def test_one_fact_in_every_wording() -> None:
    assert {w: question(REVENUE, w) for w in WORDINGS} == {
        "formal": "What was Costco's total revenue in fiscal 2021?",
        "short": "costco total revenue 2021",
        "ticker": "COST total revenue FY21",
        "everyday": "how much did costco make in sales in 2021",
        "typo": "what was costcos total revene 2021",
        "chatty": "hey can you tell me what costcos total revenue was for 2021? thanks",
    }


def test_every_item_is_known_and_its_wordings_differ() -> None:
    for key in ITEMS:
        assert key in METRICS or key in COMPUTED
        assert len({question(Fact("KO", 2025, key, 1.0), w) for w in ALL_WORDINGS}) == len(
            ALL_WORDINGS
        )


def test_no_question_is_ambiguous() -> None:
    # "margin" alone would be answered with a choice, whatever the wording.
    for key in ITEMS:
        for w in WORDINGS:
            if w != "typo":
                assert not clarify_margin(question(Fact("KO", 2025, key, 1.0), w))


def test_library_companies_outside_the_training_data() -> None:
    library = [
        {"ticker": "KO", "fiscal_years": [2017, 2025, 2021]},
        {"ticker": "AAPL", "fiscal_years": [2026]},  # in the training data
        {"ticker": "ZZZ", "fiscal_years": [2026]},  # added by a visitor
    ]
    assert "AAPL" in TRAIN_TICKERS
    assert filings_to_test(library) == [("KO", 2025)]


def test_values_come_from_the_reported_facts() -> None:
    assert value_of("revenue", 2021, FACTS) == 195_929e6
    assert value_of("net_margin", 2021, FACTS) == pytest.approx(2.5555, abs=1e-3)
    assert value_of("revenue_growth", 2021, FACTS) == pytest.approx(17.49, abs=0.01)
    assert value_of("revenue_growth", 2020, FACTS) is None  # no 2019 value


def test_items_rotate_and_missing_ones_are_passed_over() -> None:
    first = pick_facts("COST", 2021, FACTS, 2, start=0)
    assert [f.key for f in first] == ["revenue", "net_income"]
    later = pick_facts("COST", 2021, FACTS, 2, start=ITEMS.index("capex"))
    assert [f.key for f in later] == ["net_margin", "revenue_growth"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Total revenue, FY2021: $195,929 million [Source 1]", True),
        ("Total revenue was $195.9 billion [Source 1].", True),
        ("Total revenue: $195,929,000 thousand [Source 2]", True),
        ("Total revenue: $195,929 [Source 1]", False),  # no unit: off by a million
        ("Total revenue: $166,761 million [Source 1]", False),  # the year before
        # Only the result line counts, not an input that happens to be the value.
        ("A = Revenue: $195,929 million\nFormula: A / 2\nAnswer: $97,964.5 million", False),
    ],
)
def test_amounts_are_compared_with_their_unit(answer: str, expected: bool) -> None:
    assert states(answer, REVENUE) is expected


def test_percentages() -> None:
    assert states("Answer: 17.5% [Source 1]", GROWTH)
    assert states("Sales fell by 5.2 percent", Fact("COST", 2021, "revenue_growth", -5.21))
    assert not states("Answer: 17.5 million", GROWTH)
    assert not states("Answer: 14.9%", GROWTH)
    # Amazon's report prints its 12.38% growth as "12%".
    amazon = Fact("AMZN", 2025, "revenue_growth", 12.378)
    assert states("Year-over-year revenue growth, 2025: 12% [Source 1]", amazon)
    assert not states("Answer: 12.0%", amazon)
    assert not states("Answer: 13%", amazon)


def test_a_loss_stated_as_a_profit_is_not_the_value() -> None:
    margin = Fact("BA", 2022, "operating_margin", -5.3)
    assert not states("Answer: 5.3% [Source 2]", margin)
    assert states("Answer: -5.3% [Source 2]", margin)
    assert states("Operating loss as a share of sales, 2022: 5.3% [Source 2]", margin)
    income = Fact("BA", 2022, "net_income", -4_935e6)
    assert states("Net income, 2022: $(4,935) million [Source 2]", income)
    assert not states("Net income, 2022: $4,935 million [Source 2]", income)


def test_a_profit_stated_as_a_loss_is_not_the_value() -> None:
    income = Fact("AMZN", 2017, "net_income", 3_033e6)
    assert not states("Net loss, 2017: $3,033 million [Source 1]", income)
    assert states("Net income (loss), 2017: $3,033 million [Source 1]", income)
    assert states("Net income decreased to $3,033 million in 2017 [Source 1]", income)
    spending = Fact("AMZN", 2017, "capex", 11_955e6)
    assert states("Capital expenditure, 2017: $(11,955) million [Source 1]", spending)


def test_outcomes() -> None:
    good = "Total revenue, FY2021: $195,929 million [Source 1]"
    assert outcome({"refused": False, "answer": good}, REVENUE) == "right"
    assert outcome({"refused": False, "answer": "$1 million"}, REVENUE) == "wrong"
    assert outcome({"refused": True, "answer": good}, REVENUE) == "declined"


def test_summary_pairs_each_wording_with_the_formal_question() -> None:
    results = {
        "formal": ["right", "right", "wrong", "declined"],
        "short": ["right", "declined", "right", "declined"],
    }
    rows = [
        {"fact": f"f{i}", "wording": w, "outcome": o}
        for w, outcomes in results.items()
        for i, o in enumerate(outcomes)
    ]
    short = summarize(rows)["short"]
    assert (short["right"], short["wrong"], short["declined"]) == (2, 0, 2)
    assert (short["lost"], short["gained"], short["mcnemar_p"]) == (1, 1, 1.0)


def test_the_app_can_tell_which_company_and_year_each_wording_means() -> None:
    companies = {"KO": "Coca Cola Co", "PEP": "Pepsico Inc", "COST": "Costco Wholesale Corp"}
    for ticker in companies:
        for w in WORDINGS:
            text = question(Fact(ticker, 2021, "revenue", 1.0), w)
            assert detect_tickers(text, companies) == [ticker], text
            assert detect_year(text) == 2021, text
    assert set(NAMES) >= set(companies)
