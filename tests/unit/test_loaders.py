from __future__ import annotations

from pathlib import Path

import pytest

from finsight.data import (
    clean_financebench,
    clean_qa10k,
    load_financebench,
    load_qa10k,
    read_jsonl,
)

FIXTURES = Path(__file__).parents[1] / "fixtures"


# --------------------------------------------------------------------------- #
# read_jsonl
# --------------------------------------------------------------------------- #


def test_read_jsonl_skips_blank_lines() -> None:
    rows = list(read_jsonl(FIXTURES / "qa10k_sample.jsonl"))
    assert len(rows) == 6


def test_read_jsonl_reports_line_of_bad_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"a": 1}\n{not json}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2"):
        list(read_jsonl(bad))


def test_read_jsonl_rejects_non_object(tmp_path: Path) -> None:
    bad = tmp_path / "list.jsonl"
    bad.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected an object"):
        list(read_jsonl(bad))


# --------------------------------------------------------------------------- #
# financial-qa-10K
# --------------------------------------------------------------------------- #


def test_load_qa10k_keeps_valid_rows_and_reports_drops() -> None:
    examples, report = load_qa10k(FIXTURES / "qa10k_sample.jsonl")

    assert report.total == 6
    assert report.kept == 3
    assert report.dropped == {"duplicate": 1, "empty_question": 1, "empty_context": 1}
    assert [e.ticker for e in examples] == ["NVDA", "AAPL", "MSFT"]


def test_qa10k_ticker_is_uppercased_and_text_stripped() -> None:
    examples, _ = clean_qa10k(
        [{"question": "  Q? ", "answer": " A ", "context": " C ", "ticker": " nvda "}]
    )
    (ex,) = examples
    assert (ex.question, ex.answer, ex.context, ex.ticker) == ("Q?", "A", "C", "NVDA")


def test_qa10k_missing_filing_is_allowed() -> None:
    examples, report = clean_qa10k(
        [{"question": "Q", "answer": "A", "context": "C", "ticker": "X"}]
    )
    assert report.kept == 1
    assert examples[0].filing == ""


def test_qa10k_same_question_different_ticker_is_not_duplicate() -> None:
    row = {"question": "Q", "answer": "A", "context": "C"}
    examples, _ = clean_qa10k([{**row, "ticker": "AAPL"}, {**row, "ticker": "MSFT"}])
    assert len(examples) == 2


def test_clean_report_summary() -> None:
    _, report = load_qa10k(FIXTURES / "qa10k_sample.jsonl")
    assert report.summary() == (
        "kept 3/6 (dropped: duplicate=1, empty_context=1, empty_question=1)"
    )


# --------------------------------------------------------------------------- #
# FinanceBench
# --------------------------------------------------------------------------- #


def test_load_financebench_keeps_valid_rows_and_reports_drops() -> None:
    examples, report = load_financebench(FIXTURES / "financebench_sample.jsonl")

    assert report.total == 5
    assert [e.id for e in examples] == ["fb_001", "fb_002"]
    assert report.dropped == {"duplicate": 1, "no_evidence": 1, "empty_question": 1}


def test_financebench_evidence_parsing() -> None:
    examples, _ = load_financebench(FIXTURES / "financebench_sample.jsonl")
    first, second = examples

    assert first.evidence[0].page_num == 59
    # string page number is parsed; the empty evidence passage is skipped
    assert len(second.evidence) == 1
    assert second.evidence[0].page_num == 54


@pytest.mark.parametrize("page", [None, "abc", 1.5, True, -1])
def test_financebench_unparseable_page_is_none_or_int(page: object) -> None:
    row = {
        "financebench_id": "x",
        "question": "Q",
        "answer": "A",
        "doc_name": "D",
        "evidence": [{"evidence_text": "t", "evidence_page_num": page}],
    }
    examples, _ = clean_financebench([row])
    result = examples[0].evidence[0].page_num
    assert result is None or (isinstance(page, int) and result == page)


def test_financebench_evidence_not_a_list_is_dropped() -> None:
    row = {
        "financebench_id": "x",
        "question": "Q",
        "answer": "A",
        "doc_name": "D",
        "evidence": "oops",
    }
    _, report = clean_financebench([row])
    assert report.dropped == {"no_evidence": 1}
