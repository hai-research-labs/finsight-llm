import math
from pathlib import Path

import pytest

from finsight.evals.scoring import (
    Scored,
    answer_kind,
    by_group,
    evidence_overlap,
    first_hit_rank,
    mcnemar_p,
    normalize,
    number_match,
    parse_numbers,
    summarize,
    token_f1,
    value_match,
)


def test_parse_numbers_ignores_citations() -> None:
    assert parse_numbers("Capex was $1,577 million. [Source 2]") == [1577.0]


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("Capex was $1,577 million [Source 1]", "$1577.00", True),
        ("Capex was $1,590 million", "$1577.00", True),  # within 1%
        ("Capex was $1,700 million", "$1577.00", False),
        ("Margin was 24.5%", "24.5%", True),
        ("No idea", "$1577.00", False),
        ("Anything", "Yes, it improved.", None),
        # years are context, not answers
        ("In FY2022 the ratio rose.", "The ratio was 5.1% in FY2022.", False),
        ("Revenue grew in 2022 and 2021.", "Yes, it grew 13% from 2021 to 2022.", False),
        ("It grew 13% from 2021 to 2022.", "Yes, it grew 13% from 2021 to 2022.", True),
        ("Only years: 2021", "Compared with FY2021", None),
        ("Capex was $2,022 million", "$2022.00", True),
    ],
)
def test_number_match(pred: str, gold: str, expected: bool | None) -> None:
    assert number_match(pred, gold) is expected


MILLIONS = "What was capex in FY2022? Answer in USD millions."
RATIO = "What is the FY2017 return on assets? Round to two decimal places."


@pytest.mark.parametrize(
    ("question", "pred", "gold", "expected"),
    [
        (MILLIONS, "Capex, FY2025: $141,871 thousand [Source 2]", "$142 million", True),
        (MILLIONS, "Capex was $1,577 [Source 2]", "$1577.00", True),
        (MILLIONS, "Capex was $1.58 billion", "$1577.00", True),
        (MILLIONS, "Capex was $1,577 thousand", "$1577.00", False),
        ("Capex in FY2022?", "$4 million", "$4 billion", False),
        ("Capex in FY2022?", "$4,625 million", "$4.60 billion", True),
        ("Capex in FY2022?", "$381.6 million", "$382 million", True),
        (RATIO, "Answer: 1.42%", "0.01", True),
        (RATIO, "Answer: 0.01%", "0.01", False),
        (RATIO, "Answer: 1.42", "0.01", False),
        ("What is the margin in percent?", "Answer: 6.2%", "6.2", True),
        ("What is the margin?", "Answer: 6.2%", "6.2%", True),
        ("What is the margin?", "$6.2 million", "6.2%", False),
        ("Net income in USD millions?", "$-315 million", "$315 million", False),
        ("Net income in USD millions?", "-$315 million", "$-315.00", True),
        ("Capex in USD millions?", "In 2022 I found nothing", "$2022.00", False),
        ("Did it improve?", "Yes", "Yes, compared with FY2021", None),
    ],
)
def test_value_match(question: str, pred: str, gold: str, expected: bool | None) -> None:
    assert value_match(pred, gold, question) is expected


def test_normalize_and_token_f1() -> None:
    assert normalize("The Revenue, grew! [Source 1]") == ["revenue", "grew"]
    assert token_f1("revenue grew", "Revenue grew.") == 1.0
    assert token_f1("cats", "revenue grew") == 0.0
    assert 0 < token_f1("revenue grew fast", "revenue grew") < 1
    assert token_f1("", "") == 1.0


def row(group: str, refused: bool = False, nm: bool | None = True, f1: float = 1.0) -> Scored:
    return Scored(
        id="x",
        group=group,
        refused=refused,
        cited=not refused,
        grounded=not refused,
        number_match=nm,
        token_f1=f1,
    )


def test_summarize_rates() -> None:
    s = summarize([row("a"), row("a", refused=True, nm=False, f1=0.0), row("a", nm=None)])
    assert s["n"] == 3
    assert s["refusal_rate"] == pytest.approx(1 / 3)
    assert s["number_match"] == 0.5 and s["n_numeric"] == 2
    assert s["token_f1"] == pytest.approx(2 / 3)


def test_summarize_empty_and_no_numeric() -> None:
    assert summarize([]) == {"n": 0}
    assert math.isnan(float(summarize([row("a", nm=None)])["number_match"]))


def test_by_group_has_all_and_each_group() -> None:
    groups = by_group([row("a"), row("b")])
    assert set(groups) == {"all", "a", "b"}
    assert groups["all"]["n"] == 2


EVIDENCE = (
    "Purchases of property, plant and equipment (PP&E) (1,577) (1,373) (1,420) "
    "Proceeds from sale of PP&E and other assets 262 49 58"
)


def test_evidence_overlap_survives_formatting_differences() -> None:
    # same table as parsed from HTML: pipes, dollar signs, different spacing
    html_chunk = (
        "Purchases of property, plant and equipment (PP&E) | $ | (1,577) | (1,373) | (1,420)\n"
        "Proceeds from sale of PP&E and other assets | 262 | 49 | 58"
    )
    assert evidence_overlap(html_chunk, EVIDENCE) > 0.8
    assert evidence_overlap("Risk factors include competition and regulation.", EVIDENCE) == 0.0
    assert evidence_overlap("", EVIDENCE) == 0.0


def test_first_hit_rank() -> None:
    other = "Our employees are our most important asset and we invest in them."
    assert first_hit_rank([other, EVIDENCE], [EVIDENCE]) == 2
    assert first_hit_rank([other], [EVIDENCE]) is None
    assert first_hit_rank([], [EVIDENCE]) is None


def test_answer_kind_separates_figures_from_judgments() -> None:
    assert answer_kind("$1577.00") == "number"
    assert answer_kind("24.26") == "number"
    assert answer_kind("Yes, margins rose from 5.8% to 7.1%.") == "judgment"
    assert answer_kind("The consumer segment shrunk by 0.9% organically.") == "judgment"
    assert answer_kind("Commercial airlines and the US government") == "text"


def test_mcnemar() -> None:
    assert mcnemar_p(0, 0) == 1.0
    assert mcnemar_p(7, 4) == pytest.approx(0.549, abs=1e-3)  # base vs v3 on FinanceBench
    assert mcnemar_p(20, 5) < 0.01


def test_index_fingerprint_changes_with_the_passages(tmp_path: Path) -> None:
    from finsight.evals.scoring import index_fingerprint

    assert index_fingerprint(tmp_path)["sha256"] is None
    (tmp_path / "chunks.jsonl").write_text('{"text": "a"}\n{"text": "b"}\n')
    first = index_fingerprint(tmp_path)
    assert first["chunks"] == 2
    (tmp_path / "chunks.jsonl").write_text('{"text": "a"}\n{"text": "c"}\n')
    assert index_fingerprint(tmp_path)["sha256"] != first["sha256"]
