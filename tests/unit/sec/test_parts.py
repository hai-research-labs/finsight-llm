"""finsight.sec.parts: figures of segments, products and regions, without the model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from finsight.llm import FakeLLM
from finsight.schemas import AskRequest, AskResponse
from finsight.sec.edgar import EdgarError, FilingRef
from finsight.sec.parts import PartFigure, PartsLookup, find, read
from finsight.sec.series import SeriesLookup
from finsight.service import AnswerService

COMPANIES = {"NUE": "NUCOR CORP"}
SALES = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
AXES = {
    "segment": "us-gaap:StatementBusinessSegmentsAxis",
    "product": "srt:ProductOrServiceAxis",
    "region": "srt:StatementGeographicalAxis",
}
OWN = '<xbrldi:explicitMember dimension="srt:ConsolidationItemsAxis">us-gaap:OperatingSegmentsMember</xbrldi:explicitMember>'  # noqa: E501
LABELS = {
    "Mills": "Steel Mills",
    "Products": "Steel Products",
    "Raw": "Raw Materials",
    "US": "U.S.",
    "Medical": "Bars and Wire",
    "Global": "Global Tubes Division",
    "Service": "Services",
    "Phone": "iBeam",
    "Club": "Club",
    "Trade": "Business Group",
}
MEASURES = {SALES: "Net sales", "us-gaap:Revenues": "Total revenues"}
# (kind, member, tag, million dollars, the segment's own measure)
ROWS = [
    ("segment", "Mills", SALES, 20_003, False),
    ("segment", "Mills", "us-gaap:OperatingIncomeLoss", 2_100, True),
    ("segment", "Products", SALES, 9_500, False),
    ("segment", "Raw", SALES, 1_800, False),
    ("segment", "Raw", SALES, 11_000, True),
    ("region", "US", SALES, 28_000, False),
    ("product", "Medical", SALES, 700, False),
    ("segment", "Global", SALES, 640, False),
    ("product", "Service", SALES, 55, False),
    ("segment", "Global", "us-gaap:OperatingIncomeLoss", -19, True),
    ("product", "Phone", SALES, 20, False),
    ("segment", "Club", SALES, 480, True),
    ("segment", "Trade", SALES, 77, False),
    ("segment", "Club", "us-gaap:Revenues", 490, True),
]


def report(year: int, scale: int = 1) -> str:
    contexts, figures = [], []
    for i, (kind, member, tag, value, own) in enumerate(ROWS):
        contexts.append(
            f'<xbrli:context id="c{i}"><xbrli:entity><xbrli:segment><xbrldi:explicitMember '
            f'dimension="{AXES[kind]}">x:{member}</xbrldi:explicitMember>{OWN if own else ""}'
            f"</xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>{year}-01-01"
            f"</xbrli:startDate><xbrli:endDate>{year}-12-31</xbrli:endDate></xbrli:period>"
            "</xbrli:context>"
        )
        figures.append(
            f'<ix:nonFraction name="{tag}" contextRef="c{i}" unitRef="usd" scale="6"'
            f"{' sign="-"' if value < 0 else ''}>{abs(value) * scale:,}</ix:nonFraction>"
        )
    unit = '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
    return f"<html>{''.join(contexts)}{unit}{''.join(figures)}</html>"


class Reports:
    """The SEC's site, with 10-Ks for fiscal 2024 and 2025."""

    def __init__(self) -> None:
        self.downloads = 0

    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
        year = fiscal_year or 2025
        if year not in (2024, 2025):
            raise EdgarError(f"No 10-K found for {ticker} (fiscal year {year})")
        return FilingRef(
            ticker, "NUCOR CORP", 73309, f"a-{year}", "a.htm", "", year, f"{year + 1}-02-27"
        )

    def fetch_html(self, ref: FilingRef) -> str:
        self.downloads += 1
        return report(ref.fiscal_year, 1 if ref.fiscal_year == 2025 else 2)

    def fetch_labels(self, ref: FilingRef) -> dict[str, Any]:
        tags = {f"x_{m}": {"lang": {"en-us": {"role": {"label": n}}}} for m, n in LABELS.items()}
        for name, words in MEASURES.items():
            tags[name.replace(":", "_")] = {"lang": {"en-us": {"role": {"terseLabel": words}}}}
        return {"instance": {"a.htm": {"tag": tags}}}

    def lookup(self, ticker: str) -> tuple[int, str]:
        raise EdgarError("offline")

    def company_facts(self, cik: int) -> dict[str, Any]:
        raise EdgarError("offline")


def ask(
    question: str, reports: Reports | None = None, directory: Path | None = None
) -> AskResponse:
    reports = reports or Reports()
    service = AnswerService(FakeLLM(reply="should not be called"))
    service.series = SeriesLookup(lambda: reports, lambda: COMPANIES)
    service.parts = PartsLookup(lambda: reports, directory)
    return service.answer(AskRequest(question=question))


@pytest.mark.parametrize(
    ("question", "figure"),
    [
        ("What was Nucor's revenue in its Steel Mills segment in fiscal 2025?", "$20,003 million"),
        ("nucor steel mill sales FY25", "$20,003 million"),
        ("how much net sales did Nucor make from steel mills in 2024", "$40,006 million"),
        ("Nucor steel mills operating profit 2025", "$2,100 million"),
        ("Nucor's revenue in the United States in 2025", "$28,000 million"),
        ("Nucor US sales 2025", "$28,000 million"),
        ("Nucor global tubes revenue", "$640 million"),  # no year: the latest report
        ("Nucor tubes revenue 2025", "$640 million"),  # "Global Tubes Division"
        ("Nucor services revenue 2025", "$55 million"),
        ("Nucor steel mills net sales for the year ended December 31, 2024", "$40,006 million"),
        ("Nucor Steel Mills business unit sales 2025", "$20,003 million"),
        ("Nucor Business revenue 2025", "$77 million"),  # as "Verizon Business revenue"
    ],
)
def test_a_part_is_answered_from_the_reports_tags(question: str, figure: str) -> None:
    result = ask(question)
    assert not result.refused and result.verification == "sec_verified"
    assert figure in result.answer
    assert result.series is not None
    assert result.series.points[0].filing_url is not None


def test_a_part_given_in_two_ways_shows_both() -> None:
    result = ask("Nucor raw materials revenue 2025")
    assert "FY2025: $1,800 million (its part of the company's total revenue)" in result.answer
    assert "FY2025: $11,000 million (before eliminations)" in result.answer
    assert "fiscal 2025, as" in result.answer


def test_a_word_shared_with_the_companys_name_is_not_lost() -> None:
    """Found on staging: "CVS Health Services segment" showed the product line "Services"."""
    end = "2023-12-31"
    figures = [
        PartFigure("revenue", "Services", "Services", "product", 2023, end, 12.0, False),
        PartFigure("revenue", "Health Services", "", "segment", 2023, end, 187.0, False),
    ]
    companies = {"CVS": "CVS HEALTH Corp"}

    def found(question: str) -> tuple[list[float], tuple[str, ...]] | None:
        reading = read(question, "CVS", companies)
        hit = find(reading, figures, 2023, companies) if reading else None
        return ([f.value for f in hit.figures], hit.parts) if hit else None

    assert found("CVS Health Services segment revenue 2023") == ([187.0], ())
    assert found("CVS Health Services revenue 2023") == ([], ("Services", "Health Services"))
    # The questions offered then, and a name that ends before the part begins.
    assert found("CVS Health Corp Services revenue 2023") == ([12.0], ())
    assert found("CVS Health Corp Health Services revenue 2023") == ([187.0], ())
    assert found("CVS Health's services revenue 2023") == ([12.0], ())
    assert found("CVS services segment revenue 2023") == ([], ("Health Services",))


def test_two_measures_of_one_segment_are_told_apart() -> None:
    result = ask("Nucor club sales 2025")  # as "Walmart U.S. net sales", found on staging
    assert 'FY2025: $480 million ("Net sales" in the report, before eliminations)' in result.answer
    assert '$490 million ("Total revenues" in the report, before eliminations)' in result.answer


def test_a_loss_has_its_sign_before_the_dollar() -> None:
    assert "FY2025: -$19 million" in ask("Nucor global tubes operating loss 2025").answer


def test_a_name_keeps_its_capitals() -> None:
    assert ask("Nucor ibeam sales 2025").answer.startswith("iBeam revenue of NUCOR CORP")


@pytest.mark.parametrize(
    ("question", "choices"),
    [
        (
            "Nucor steel revenue 2025",
            ["Nucor Corp Steel Mills revenue 2025", "Nucor Corp Steel Products revenue 2025"],
        ),
        # A larger part of the company than the one asked for is not its figure.
        ("Nucor wire sales 2025", ["Nucor Corp Bars and Wire revenue 2025"]),
    ],
)
def test_an_unclear_name_gets_a_question_back(question: str, choices: list[str]) -> None:
    result = ask(question)
    assert result.refused and result.reason == "ambiguous"
    assert result.suggestions == choices
    for choice in choices:
        assert not ask(choice).refused


@pytest.mark.parametrize(
    "question",
    [
        "Nucor revenue 2025",
        "Nucor steel mills cost of sales 2025",
        "Nucor steel mills share of sales in 2025",
        "growth of Nucor's steel mills sales in 2025",
        "Nucor sales in the US excluding steel mills in 2025",
        "Nucor sales in Canada in 2025",
        "Nucor steel mills tons sold in 2025",
        "How does Nucor recognize revenue?",
        "Nucor steel mills revenue 2019",  # no such report here
        "Nucor steel mills unit sales 2025",  # pieces, not dollars
        "Nucor services segment revenue 2025",  # "Services" is a product line
        "Nucor steel mills sales for the nine months ended September 30, 2025",
        "Nucor steel mills sales for the year ended June 30, 2025",
    ],
)
def test_other_questions_go_to_the_search(question: str) -> None:
    result = ask(question)
    assert result.reason == "no_sources"


def test_whole_company_questions_do_not_load_a_report() -> None:
    assert read("Nucor revenue 2025", "NUE", COMPANIES) is None
    assert read("Nucor total net sales in fiscal 2025", "NUE", COMPANIES) is None


def test_a_report_is_read_once_and_kept(tmp_path: Path) -> None:
    reports = Reports()
    for _ in range(2):  # the second time as after a restart
        assert not ask("Nucor steel mills revenue 2025", reports, tmp_path).refused
    assert reports.downloads == 1
    (kept,) = tmp_path.glob("*.json")
    kept.write_text('{"reader": 0, "figures": []}', "utf-8")  # by an older release
    assert not ask("Nucor steel mills revenue 2025", reports, tmp_path).refused
    assert reports.downloads == 2


def test_the_search_answers_when_the_sec_is_unreachable() -> None:
    class Broken(Reports):
        def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
            raise EdgarError("GET https://data.sec.gov -> HTTP 503")

    result = ask("Nucor steel mills revenue 2025", Broken())
    assert result.reason == "no_sources"
    assert result.trace is not None
    assert "report tags" in [s.name for s in result.trace.steps]
