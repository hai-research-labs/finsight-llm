"""finsight.evals.breakdown: questions with one right answer, read from tags and tables."""

from __future__ import annotations

from datetime import date

from finsight.evals.breakdown import (
    DiscussionFigure,
    company_name,
    discussion_questions,
    part_questions,
    read_discussion,
    sample,
)
from finsight.sec.inline import TaggedFact

SEGMENT = "us-gaap:StatementBusinessSegmentsAxis"
PRODUCT = "srt:ProductOrServiceAxis"
REGION = "srt:StatementGeographicalAxis"
SALES = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
OWN = ("srt:ConsolidationItemsAxis", "us-gaap:OperatingSegmentsMember")
BETWEEN = ("srt:ConsolidationItemsAxis", "us-gaap:IntersegmentEliminationMember")
MILLS, RAW, ASIA = (SEGMENT, "x:Mills"), (SEGMENT, "x:Raw"), (REGION, "srt:AsiaMember")
WORDS = {
    "x:Mills": "Steel mills",
    "x:Raw": "Raw materials",
    "x:RawProduct": "Raw materials",
    "srt:AsiaMember": "ASIA PACIFIC",
    "x:Rest": "Rest of world",
}


def fact(value: float, *members: tuple[str, str], tag: str = SALES, year: int = 2025) -> TaggedFact:
    start, end = date(year, 1, 1), date(year, 12, 31)
    return TaggedFact(tag, value, "USD", start, end, members)


def ask(*facts: TaggedFact) -> dict[str, tuple[str, tuple[float, ...]]]:
    questions = part_questions("NUE", "Nucor", 2025, facts, WORDS)
    return {q.question: (q.kind, q.answers) for q in questions}


def test_a_part_with_one_figure_is_a_clear_question() -> None:
    assert ask(
        fact(20_003e6, MILLS, OWN),  # the segment's own figure
        fact(5_067e6, MILLS, BETWEEN),  # sales to other segments, another item
        fact(900e6, ASIA, year=2024),
    ) == {
        "What was Nucor's revenue in its Steel mills segment in fiscal 2025?": (
            "part",
            (20_003e6,),
        ),
        "What was Nucor's revenue in Asia Pacific in fiscal 2024?": ("part", (900e6,)),
    }


def test_two_figures_for_the_same_words_are_ambiguous() -> None:
    both = {
        "What was the revenue of Nucor's Raw materials in fiscal 2025?": (
            "ambiguous",
            (8_554.6e6, 3_166.4e6),
        )
    }
    assert ask(fact(3_166.4e6, RAW), fact(8_554.6e6, RAW, OWN)) == both
    # the same words for a segment and for a product
    assert ask(fact(3_166.4e6, (PRODUCT, "x:RawProduct")), fact(8_554.6e6, RAW)) == both


def test_a_rounded_repetition_is_the_same_figure() -> None:
    (only,) = ask(fact(2.1e9, MILLS), fact(2_073e6, MILLS)).values()
    assert only == ("part", (2_073e6,))
    # two figures that differ, but too little for an answer to tell them apart
    assert not ask(fact(481e6, MILLS), fact(478e6, MILLS))


def test_a_country_keeps_its_name_when_its_label_comes_from_another_table() -> None:
    facts = [fact(1e9, (REGION, "country:US"))]
    (question,) = part_questions("DHR", "Danaher", 2025, facts, {"country:US": "U.S. Pension"})
    assert question.question == "What was Danaher's revenue in the United States in fiscal 2025?"


def test_what_is_no_clear_part_is_left_out() -> None:
    assert not ask(
        fact(1e9),  # the whole company
        fact(2e9, MILLS, ASIA),  # one part of another
        fact(3e9, (REGION, "x:Rest")),  # a remainder
        fact(4e9, MILLS, year=2022),
        fact(0.0, MILLS),  # a dash
        fact(5e9, MILLS, tag="us-gaap:InterestExpense"),
        TaggedFact(SALES, 6e9, "USD", date(2025, 10, 1), date(2025, 12, 31), (MILLS,)),
    )


def test_the_final_test_uses_other_words() -> None:
    facts = [fact(20_003e6, MILLS)]
    first = part_questions("NUE", "Nucor", 2025, facts, WORDS)
    final = part_questions("NUE", "Nucor", 2025, facts, WORDS, "final")
    assert first[0].question != final[0].question
    assert first[0].answers == final[0].answers


def test_company_names() -> None:
    assert company_name("VERTEX PHARMACEUTICALS INC / MA") == "Vertex Pharmaceuticals"
    assert company_name("KLA CORP") == "KLA"
    assert company_name("AIR PRODUCTS & CHEMICALS, INC.") == "Air Products & Chemicals"


def table(*rows: str) -> str:
    """Rows of cells; "2025^3" covers three columns."""

    def cell(text: str) -> str:
        words, _, width = text.partition("^")
        return f"<td colspan={width or 1}>{words}</td>"

    cells = ("".join(cell(c) for c in row.split("|")) for row in rows)
    return "<table>" + "".join(f"<tr>{c}</tr>" for c in cells) + "</table>"


PLAIN = table(
    "|Year Ended December 31,",
    "|2025^3|2024^3|% Change^2",
    "Outside steel shipments (1)|19,848^2||18,480^2||7|%",
    "Rebar sales, net (a)(b)|$|(11|)|$|20||-45|%",
    "Gross margin||11.9|%||13.3|%||",
)
STATEMENT = (
    '<table><tr><td>Net sales</td><td><ix:nonFraction name="x:y">1</ix:nonFraction></td></tr>'
    "</table>"
)


def test_figures_of_the_discussion() -> None:
    page = (
        table("|2025|2024", "Before the discussion|1|2")
        + "<p>Item 7. Management's Discussion and Analysis</p>"
        + PLAIN
        + "<p>Item 8. Financial Statements</p>"
        + table("|2025|2024", "After the discussion|1|2")
        + STATEMENT
    )
    found = read_discussion(page)
    assert found.figures == [
        DiscussionFigure("Outside steel shipments", 2025, 19848, False),
        DiscussionFigure("Outside steel shipments", 2024, 18480, False),
        DiscussionFigure("Rebar sales, net", 2025, -11, False),
        DiscussionFigure("Rebar sales, net", 2024, 20, False),
        DiscussionFigure("Gross margin", 2025, 11.9, True),
        DiscussionFigure("Gross margin", 2024, 13.3, True),
    ]
    assert found.statement_rows == {"net sales"}


def test_tables_whose_columns_need_more_than_a_year_are_not_read() -> None:
    def read(*rows: str) -> list[DiscussionFigure]:
        page = "<p>Item 7. Management</p>" + table(*rows, "Tons in stock|5|6|7|8")
        return [f for f in read_discussion(page).figures if f.label != "Tons in stock"]

    row = "Steel shipments|1|2|3|4"
    assert not read("|U.S.|International", "|2025|2024|2025|2024", row)
    assert not read("|First quarter|Second quarter", row)
    # a share of sales between the years, under a heading of its own or under the year's
    shares = read("|2025|% of sales|2024|% of sales", row)
    assert [(f.year, f.value) for f in shares] == [(2025, 1), (2024, 3)]
    assert not read("|2025^2|2024^2", row)
    # below a heading inside the table the label alone says too little
    figures = read("|2025|2024", "Steel shipments|1|2", "Raw materials:", "Total tons|3|4")
    assert {f.label for f in figures} == {"Steel shipments"}


def labels_asked(*figures: DiscussionFigure, rows: frozenset[str] = frozenset()) -> set[str]:
    facts = [fact(7_761e6)]
    return {q.item for q in discussion_questions("NUE", "Nucor", 2025, figures, facts, rows)}


def test_only_rows_that_speak_for_themselves_become_questions() -> None:
    def row(label: str, value: float, percent: bool = False) -> DiscussionFigure:
        return DiscussionFigure(label, 2025, value, percent)

    assert labels_asked(
        row("Outside steel shipments", 19848),
        row("Gross margin", 11.9, percent=True),
        row("Gross profit", 48.8, percent=True),  # a share of what?
        row("Working capital", 7761),  # tagged elsewhere in the report
        row("Total steel shipments", 25271),
        row("Free cash flow", 1),
        row("Free cash flow", 2),  # another table says something else
        row("Net cash used", 3226),
        row("Rebar fabrication sales", 1179),  # tons; the notes give the revenue
        rows=frozenset({"net cash used", "rebar fabrication"}),
    ) == {"Outside steel shipments", "Gross margin"}


def test_a_sample_is_spread_over_items_and_repeatable() -> None:
    facts = [
        fact(1e9 + i * 1e8, (SEGMENT, f"x:P{i}"), tag=tag)
        for i in range(9)
        for tag in (SALES, "us-gaap:OperatingIncomeLoss")
    ]
    words = {f"x:P{i}": f"Segment-{chr(65 + i)}lpha".replace("Segment-", "Unit ") for i in range(9)}
    questions = part_questions("NUE", "Nucor", 2025, facts, words)
    chosen = sample(questions, {"part": 4}, "42")
    assert chosen == sample(questions, {"part": 4}, "42")
    assert sorted(q.item for q in chosen) == ["operating_income"] * 2 + ["revenue"] * 2


def tables_named(*rows: str, before: str = "The table below shows this.") -> dict[str, str]:
    page = f"<p>Item 7. Management</p><p>{before}</p>" + table(*rows)
    return {f.label: f.table for f in read_discussion(page).figures if f.year == 2025}


def test_a_question_names_what_its_table_is_about() -> None:
    """The kinds of unclear questions that a review of the development set found."""
    # parts of a total
    found = tables_named("|2025", "Stores|232", "Systems|101", "Total capital expenditures|333")
    assert found["Stores"] == found["Systems"] == 'as part of "capital expenditures"'
    # the heading of the table, and nothing for a heading that only repeats the row
    rows = (
        "Medical Customers (thousands)|2025",
        "Services only|14,310",
        "Medical customers|18,118",
    )
    assert tables_named(*rows) == {
        "Services only": 'under "Medical Customers"',
        "Medical customers": "",
    }
    # other companies than the whole one
    found = tables_named(
        "|2025", "Net income|3", "Operating profit|1,512", before="Linde plc and its guarantors:"
    )
    assert "issuers and guarantors" in found["Net income"]
    # per share and per barrel
    found = tables_named(
        "|2025", "Pension cost|0.15", "Sales|45", before="The per share impact of our adjustments:"
    )
    assert "per-share" in found["Pension cost"] and not found["Sales"]
    found = tables_named("|2025", "Lease|3.72", "Taxes|1.10", before="Costs per Boe were:")
    assert found["Lease"] == "per barrel of oil equivalent"


def test_the_same_row_in_two_tables_needs_the_name_of_its_table() -> None:
    def ask_about(first: str, second: str) -> list[str]:
        page = "<p>Item 7. Management</p>"
        for before, row in (
            (first, "Product line exits|37"),
            (second, "Product line exits (assets)|55"),
        ):
            page += f"<p>{before}</p>" + table("|2025", row, "Other|1", "Unit costs|2")
        figures = read_discussion(page).figures
        questions = discussion_questions("SYK", "Stryker", 2025, figures, [])
        return [q.question for q in questions if "exits" in q.question]

    assert not ask_about("Charges in millions", "Charges in millions")
    assert ask_about(
        "(b) Structural optimization charges represent the costs associated with:",
        "(c) Goodwill and other impairments represent the costs associated with:",
    )[0] == (
        'What does Stryker report for "Product line exits" as part of '
        '"Structural optimization charges" in fiscal 2025?'
    )


def test_an_unadjusted_figure_is_not_called_adjusted() -> None:
    adjusted = tables_named("Adjusted (Non-GAAP)", "|2025", "Net income|2,816", "Sales|9,000")
    assert "non-GAAP" in adjusted["Net income"]
    both = tables_named(
        "|2025",
        "Operating margin|38.6%",
        "Adjusted operating margin|43.2%",
        before="Operating margin and adjusted operating margin were:",
    )
    assert both["Operating margin"] == ""


def test_a_balance_is_asked_for_the_end_of_the_year() -> None:
    def ask_for(heading: str) -> str:
        page = "<p>Item 7. Management</p>" + table(heading, "|2025", "Funds rate|4%", "Yield|3%")
        figures = read_discussion(page).figures
        return discussion_questions("PAYX", "Paychex", 2025, figures, [])[0].question

    assert ask_for("As of May 31,").endswith("at the end of fiscal 2025?")
    assert ask_for("Year Ended May 31,").endswith("in fiscal 2025?")
