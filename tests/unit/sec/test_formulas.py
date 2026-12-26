"""Reading the formula that a question asks for, and nothing when it is not certain."""

from __future__ import annotations

import pytest

from finsight.sec.formulas import growth_choices, read

COMPANIES = {"NKE": "NIKE, Inc.", "MGM": "MGM Resorts International", "GIS": "GENERAL MILLS INC"}
OCF, CAPEX, CL = "<operating_cash_flow@2022>", "<capex@2022>", "<current_liabilities@2022>"


def formula(question: str, ticker: str = "NKE") -> str | None:
    """The formula of the last year, without brackets."""
    query = read(question, ticker, COMPANIES)
    return None if query is None else query.formulas[-1][1].replace("(", "").replace(")", "")


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What was Nike's operating cash flow ratio in fiscal 2022?", f"{OCF} / {CL}"),
        ("nike fcf 2022", f"{OCF} - {CAPEX}"),
        ("What is Nike's cash from operations minus capex in FY22?", f"{OCF} - {CAPEX}"),
        ("Nike capex as a % of revenue 2022", f"{CAPEX} / <revenue@2022>"),
        (
            "What was MGM Resorts's current ratio in 2022?",
            f"<current_assets@2022> / {CL}",
        ),
        (
            "What percent of sales did nike keep as net profit in 2022",
            "<net_income@2022> / <revenue@2022>",
        ),
    ],
)
def test_usual_formulas(question: str, expected: str) -> None:
    assert formula(question, "MGM" if "MGM" in question else "NKE") == expected


def test_average_balances_are_of_two_years() -> None:
    query = read("What was Nike's inventory turnover ratio in 2022?", "NKE", COMPANIES)
    assert query is not None and query.unit == "ratio"
    assert query.needs == {("cogs", 2022), ("inventory", 2021), ("inventory", 2022)}


def test_a_definition_in_the_question_is_followed() -> None:
    text = "What was Nike's quick ratio in 2022? "
    cash = "Quick ratio is defined as: (cash + accounts receivable) / current liabilities."
    query = read(text + cash, "NKE", COMPANIES)
    assert query is not None
    assert {k for k, _ in query.needs} == {"cash", "accounts_receivable", "current_liabilities"}
    # An item the program does not know: no answer from half of the definition.
    unknown = "Quick ratio is defined as: (cash + marketable securities) / current liabilities."
    assert read(text + unknown, "NKE", COMPANIES) is None


def test_definitions_can_use_each_other() -> None:
    query = read(
        "What is the FY2019 cash conversion cycle (CCC) for General Mills? CCC is defined as: "
        "DIO - DPO. DIO is defined as: 365 * (average inventory between FY2018 and FY2019) / "
        "(FY2019 COGS). DPO is defined as: 365 * (accounts payable in FY2019) / (FY2019 COGS). "
        "Round your answer to two decimal places.",
        "GIS",
        COMPANIES,
    )
    assert query is not None and query.decimals == 2
    assert query.needs == {
        ("inventory", 2018),
        ("inventory", 2019),
        ("cogs", 2019),
        ("accounts_payable", 2019),
    }


def test_growth_averages_and_tables() -> None:
    growth = read("What was Nike's revenue growth in 2022?", "NKE", COMPANIES)
    assert growth is not None and growth.unit == "pct"
    assert growth.needs == {("revenue", 2021), ("revenue", 2022)}
    points = read("Nike change in gross margin 2021 to 2022", "NKE", COMPANIES)
    assert points is not None and points.points
    average = read("Nike 3 year average gross margin in 2022", "NKE", COMPANIES)
    assert average is not None and {y for _, y in average.needs} == {2020, 2021, 2022}
    cagr = read("Nike revenue CAGR from 2018 to 2022", "NKE", COMPANIES)
    assert cagr is not None and cagr.root == 4
    table = read("Nike gross margin for each year from 2019 to 2022", "NKE", COMPANIES)
    assert table is not None and [y for y, _ in table.formulas] == [2019, 2020, 2021, 2022]
    rates = read("What was Nike's revenue growth in 2021 and 2022?", "NKE", COMPANIES)
    assert rates is not None and [y for y, _ in rates.formulas] == [2021, 2022]
    assert rates.needs == {("revenue", 2020), ("revenue", 2021), ("revenue", 2022)}


def test_the_meanings_of_growth_over_several_years() -> None:
    assert growth_choices("Nike net income growth from 2019 to 2022?", "NKE", COMPANIES) == [
        f"{COMPANIES['NKE']} net income growth over the whole period from 2019 to 2022",
        f"{COMPANIES['NKE']} net income growth in each year from 2020 to 2022",
        f"{COMPANIES['NKE']} net income CAGR from 2019 to 2022",
    ]
    for clear in ("growth from 2021 to 2022", "CAGR from 2019 to 2022", "from 2019 to 2022"):
        assert growth_choices(f"Nike net income {clear}", "NKE", COMPANIES) == []
    # Of a part of the company: read in the report.
    for spoken in ("How much did Nike's net income grow", "Average net income growth of Nike"):
        assert len(growth_choices(f"{spoken} from 2019 to 2022?", "NKE", COMPANIES)) == 3
    one_year = read("How much did Nike's net income grow in 2022?", "NKE", COMPANIES)
    assert one_year is not None and one_year.period == "fiscal 2021 to 2022"
    assert growth_choices("Nike footwear revenue growth 2019 to 2022", "NKE", COMPANIES) == []


def test_a_year_that_ends_in_the_first_days_of_january() -> None:
    query = read("Nike gross margin for the year ended January 1, 2023", "NKE", COMPANIES)
    assert query is not None and {y for _, y in query.needs} == {2022}


@pytest.mark.parametrize(
    "question",
    [
        "What was Nike's revenue in 2022?",  # one reported figure: read in the report
        "Nike revenue 2018 to 2022",  # finsight.sec.series
        "What is Nike's current ratio?",  # no year
        "What was Nike's average inventory in 2022?",  # over which years?
        "What was the change in Nike's revenue from 2021 to 2022?",  # dollars or percent?
        "Nike 3 year average gross margin 2018 to 2022",  # that is five years
        "Nike 3 year revenue CAGR from 2018 to 2022",
        "Nike revenue growth 2018 to 2022",  # in all, or for each year?
        "Nike current ratio and quick ratio 2022",
        "What was Nike's footwear gross margin in 2022?",
        "What was Nike's gross margin in North America in 2022?",
        "In China, what was Nike's revenue growth in 2022?",
        "What was Nike's revenue growth in 2022 excluding currency changes?",
        "What was Nike's revenue growth in the fourth quarter of 2022?",
        "What was Nike's adjusted EBITDA in 2022?",
        "Nike debt to equity ratio 2022",
        "Why did Nike's gross margin decline in 2022?",
        "Is Nike's current ratio in 2022 healthy?",
        "What was Nike's gross margin target for 2022?",
        "What was the industry average gross margin in 2022 for Nike?",
        "Nike's gross margin in 2022 not 2021",
        "What was Nike's revenue growth from 2020 to 2022?",  # one rate or two?
        "What was Nike's current ratio on February 28, 2022?",
        "What was Nike's gross margin (China) in 2022?",
        "What was Nike's operating margin (USA) in 2022?",
        "What was Nike's operating margin (or adjusted operating margin) in 2022?",
        "Considering US operations, what was Nike's gross margin in 2022?",
        "Not considering China, what was Nike's gross margin in 2022?",
        "Nike gross margin in dollars 2022",
        "Nike gross margin 2022 ($)",
        "Nike gross margin 2022-12-31",  # not a subtraction
        "Nike current ratio at 2022-12-31",
        "Nike gross margin 2022-10",
        "Nike gross margin 2022 - 5",
        "Nike gross margin 365 2022",
        "What was Nike's gross margin (in USD millions) in 2022?",
        "Nike total free cash flow 2018 to 2022",  # the sum, or each year?
        "Nike gross margin for the year ended February 30, 2022",
        "US only. What was Nike's gross margin in 2022?",
        "Nike sales per employee 2022",
        "What was General Mills' current ratio in 2022?",  # another company than the ticker
    ],
)
def test_no_formula_when_it_is_not_certain(question: str) -> None:
    assert read(question, "NKE", COMPANIES) is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        # Years written inside the definition.
        (
            "What is Nike's stock turn in FY2022? Stock turn is defined as: FY2022 COGS / "
            "(average inventory between FY2021 and FY2022).",
            "<cogs@2022> / <inventory@2021> + <inventory@2022> / 2",
        ),
        (
            "What is Nike's asset step in 2022? Asset step is defined as: total assets 2022 "
            "- total assets 2020.",
            "<total_assets@2022> - <total_assets@2020>",
        ),
    ],
)
def test_years_inside_a_definition(question: str, expected: str) -> None:
    assert formula(question) == expected


def test_an_average_of_the_last_years() -> None:
    query = read("Nike 2-year average net margin in 2022", "NKE", COMPANIES)
    assert query is not None and {year for _, year in query.needs} == {2021, 2022}


@pytest.mark.parametrize(
    "question",
    [
        # A definition of something else, or against the usual meaning.
        "What is Nike's quick ratio in 2022? DPO is defined as: 365 * inventory / cogs.",
        "What is Nike's revenue growth in 2022? Revenue growth is defined as: change in net "
        "income from the prior year.",
        "What is Nike's stock turn in 2022? Stock turn is defined as: cogs / average inventory "
        "between 2022 and 2021.",
        "What is Nike's stock turn in 2022? Stock turn is defined as: cogs / 2022.",
        "What is Nike's stock turn in 2022? Stock turn is defined as: cogs / change in goodwill.",
        # The lengths of time do not fit together.
        "What was Nike's 5-year revenue CAGR from 2020 to 2022?",
        "What was Nike's 3-year average net margin from 2019 to 2022?",
        "What was Nike's average revenue growth CAGR from 2019 to 2022?",
        "Nike net margin CAGR from 2020 to 2022",
        "Nike revenue change from 2021 to 2022",  # in dollars or in percent
        "Nike free cash flow for the year ended February 30, 2022",  # no such day
        "Nike total free cash flow from 2020 to 2022",  # the sum, or each year
        "Nike gross margin in dollars 2022",
        "Nike average inventory in 2022",
        "Nike 2022",
    ],
)
def test_no_formula_when_the_question_contradicts_itself(question: str) -> None:
    assert read(question, "NKE", COMPANIES) is None


def test_decimals_follow_the_question() -> None:
    query = read("Nike current ratio in 2022, rounded to three decimal places", "NKE", COMPANIES)
    assert query is not None and query.decimals == 3
