"""The years a question asks for, and an answer that is about other years."""

from __future__ import annotations

import pytest

from finsight.sec.years import other_years, several_years, years_left_out


@pytest.mark.parametrize(
    ("question", "years"),
    [
        ("What was Walmart's total revenue from 2018 to 2020?", (2018, 2019, 2020)),
        ("Net income between FY2015 and FY2017", (2015, 2016, 2017)),
        ("revenue 2022-2020", (2020, 2021, 2022)),
        ("revenue FY18 to FY20", (2018, 2019, 2020)),
        ("revenue 2018-20", (2018, 2019, 2020)),
        # A list asks for its own years, not for those between them.
        ("Total revenue in fiscal 2001 ans 2022?", (2001, 2022)),
        ("Revenue in 2018 and in 2022", (2018, 2022)),
        ("Revenue in FY2022, FY2018 and fiscal year 2020", (2018, 2020, 2022)),
        ("Revenue 2021 vs 2022", (2021, 2022)),
        ("Revenue FY21/FY22", (2021, 2022)),
        # No year may get lost.
        ("Revenue from 2018 to 2020 and 2022", (2018, 2019, 2020, 2022)),
        ("Revenue in 2021 and from 2018 to 2019", (2018, 2019, 2021)),
        ("Revenue in 2018 for the parent and in 2020 and 2022", None),
        ("Revenue in 2018 for the parent and in 2022", None),
        ("Revenue in 2022 not 2021", None),
        ("Revenue from 2018 to 2022 except 2020", None),
        ("Revenue from 2018 to 2020, but in millions", (2018, 2019, 2020)),
        ("Revenue from 1950 to 2022", None),  # too many years
        ("Revenue in 2026 and 2026", None),
        ("What was revenue in fiscal 2026?", None),
        ("Total assets on 2022-12-31", None),
        ("Total assets in 2018-12", None),
        ("Revenue 2005 - 10-K", None),
    ],
)
def test_several_years(question: str, years: tuple[int, ...] | None) -> None:
    found = several_years(question)
    assert (found[0] if found else None) == years


MGM = (
    "Total revenue, 2022: $13,127,485 thousand [Source 2]\nTotal revenue, 2021: $9,680,140 thousand"
)

CALCULATED = "Income, FY2020: $20 million\nIncome, FY2019: $21 million\n\nAnswer: 20.5"
ENDS_ONLY = "Income, FY2018: $20 million\nIncome, FY2020: $22 million\n\nFormula: B - A\nAnswer: 2"
ADDED_UP = "Income, FY2018: $20 million\nIncome, FY2020: $22 million\n\nFormula: A + B\nAnswer: 42"
# As the model writes a calculation (finsight.checks.calculator).
INPUTS = """Inputs:
A = Total revenue, 2022: $66,608 million [Source 1]
B = Total revenue, FY2021: $62,286 million [Source 1]
C = Total revenue, FY2020: $58,158 million [Source 1]
Formula: (A + B + C) / 3
Answer: $62,350.67 million [Source 1]"""
PICKED = INPUTS.replace("Formula: (A + B + C) / 3\nAnswer: $62,350.67 million", "Answer: 2022")
HIGHEST = "Boeing's revenue the highest"
GROWTH = INPUTS.replace("(A + B + C) / 3", "(A - B) / B")


@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        ("MGM's total revenue in 2001 and 2022?", MGM, ([2001], [2021, 2022])),
        ("MGM's total revenue in 2020?", MGM, ([2020], [2021, 2022])),
        ("MGM's total revenue in 2022?", MGM, None),  # a further year is a comparison
        ("MGM's total revenue in 2021 and 2022?", MGM, None),
        ("MGM's total revenue in 2020, 2021 and 2022?", MGM, None),  # part of what was asked
        ("MGM's casino revenue from 2018 to 2022?", MGM, None),
        ("MGM's total revenue the year before 2023?", MGM, None),
        ("MGM's total revenue?", MGM, None),
        ("MGM's total revenue in 2020?", "Revenue was $5,162 million [Source 1]", None),
        ("MGM's total revenue in 2020?", "Revenue, 2021: about US$9,680 million", ([2020], [2021])),
        ("MGM's total revenue in 2020?", "Revenue, FY2021 = $9,680 million", ([2020], [2021])),
        ("Payables in 2022?", "Accounts payable 2021: $5 million", ([2022], [2021])),
        ("MGM's total revenue in 2020?", "Revenue by segment, 2021: $9,680", ([2020], [2021])),
        # A calculation needs each year that the question names.
        ("Average margin FY2018 - FY2020?", CALCULATED, ([2018], [2019, 2020])),
        ("Average margin FY18-20?", CALCULATED, ([2018], [2019, 2020])),
        ("Change in income from 2019 to 2020?", CALCULATED, None),
        # An average or a sum needs the years between them too, a change does not.
        ("Average income FY2018 - FY2020?", ENDS_ONLY, ([2019], [2018, 2020])),
        ("Three year average income 2018 to 2020?", ENDS_ONLY, ([2019], [2018, 2020])),
        ("Total income from 2018 to 2020?", ADDED_UP, ([2019], [2018, 2020])),
        ("Change in total income from 2018 to 2020?", ENDS_ONLY, None),
        # The inputs of a calculation have a name before the label.
        ("Average revenue from 2018 to 2022?", INPUTS, ([2018, 2019], [2020, 2021, 2022])),
        ("Average revenue from 2020 to 2022?", INPUTS, None),
        ("Revenue growth in 2022?", GROWTH, None),
        ("Change in revenue from 2021 to 2022?", GROWTH, None),
        # The highest of five years is not known from three, nor from one.
        (
            f"In which year from 2018 to 2022 was {HIGHEST}?",
            PICKED,
            ([2018, 2019], [2020, 2021, 2022]),
        ),
        (f"In which year from 2020 to 2022 was {HIGHEST}?", PICKED, None),
        ("Highest revenue from 2021 to 2022?", "Revenue, 2022: $5", ([2021], [2022])),
        ("Lowest revenue in 2022?", "Revenue, 2022: $5", None),
        ("Best Buy's casino revenue from 2018 to 2022?", MGM, None),
        # The year of the report is not a year asked for.
        ("According to the 2022 10-K, average income in 2020 and 2019?", CALCULATED, None),
        ("Income in the 2020 annual report?", "Income, 2019: $21", ([2020], [2019])),
        # Years that are not the year of the figure.
        ("Total debt in 2022?", "Payments due after 2027, 2022: $500 million", None),
        ("Total debt in 2022?", "Notes due 2030: $500 million\nLoans maturing in 2027: $1", None),
        ("Sales in 2022?", "Sales, fiscal year ended January 1, 2023: $94,943 million", None),
        ("Sales in 2023?", "Sales, year ended January 28, 2023: $46,298 million", None),
        ("Sales in 2022?", "Sales, year ended Dec. 31, 2021: $9,680", ([2022], [2021])),
    ],
)
def test_figures_of_another_year_than_asked(
    question: str, answer: str, expected: tuple[list[int], list[int]] | None
) -> None:
    assert other_years(question, answer) == expected


@pytest.mark.parametrize(
    ("question", "answer", "expected"),
    [
        ("MGM's casino revenue from 2018 to 2022", MGM, [2018, 2019, 2020]),
        ("MGM's casino revenue in 2021 and 2022", MGM, []),
        ("MGM's casino revenue in 2022", MGM, []),
        ("Casino revenue from 2020 to 2022", MGM + "\nThe report has nothing for 2020.", []),
        ("How did the strategy change from 2018 to 2022?", "It moved to online sales.", []),
        # A change needs only the years it names.
        ("How did income change from 2018 to 2020?", ENDS_ONLY, []),
        ("How did casino revenue change from 2018 to 2022?", MGM, [2018]),
        # The year ended January 2, 2022 is fiscal 2021.
        ("Sales in 2021 and 2020?", "Sales, year ended January 2, 2022: $5\nSales, 2020: $4", []),
    ],
)
def test_the_years_that_an_answer_leaves_out(
    question: str, answer: str, expected: list[int]
) -> None:
    assert years_left_out(question, answer) == expected
