"""Load raw JSONL files into typed, cleaned records.

Why two steps (read, then clean)?
- `read_jsonl` only parses the file.
- `clean_*` are pure functions over plain dicts, so they are unit tested
  without any download, and the report says exactly what was dropped and why.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- #
# Record types
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class QAExample:
    """One training example from virattt/financial-qa-10K."""

    question: str
    answer: str
    context: str
    ticker: str
    filing: str


@dataclass(frozen=True)
class Evidence:
    """A passage of a filing that supports a FinanceBench answer."""

    text: str
    doc_name: str
    page_num: int | None


@dataclass(frozen=True)
class FinanceBenchExample:
    """One evaluation question from the FinanceBench open sample."""

    id: str
    company: str
    doc_name: str
    question: str
    answer: str
    question_type: str
    evidence: tuple[Evidence, ...]
    doc_type: str = ""  # "10k", "10q", "8k", "Earnings"


@dataclass
class CleanReport:
    """How many rows were kept and why the rest were dropped."""

    total: int = 0
    kept: int = 0
    dropped: Counter[str] = field(default_factory=Counter)

    def drop(self, reason: str) -> None:
        self.dropped[reason] += 1

    def summary(self) -> str:
        reasons = ", ".join(f"{k}={v}" for k, v in sorted(self.dropped.items())) or "none"
        return f"kept {self.kept}/{self.total} (dropped: {reasons})"


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield one dict per non-empty line of a JSONL file."""
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON") from e
            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_no}: expected an object, got {type(record).__name__}"
                )
            yield record


def _text(record: dict[str, Any], key: str) -> str:
    """Return a stripped string field, or "" when missing or null."""
    value = record.get(key)
    return "" if value is None else str(value).strip()


# --------------------------------------------------------------------------- #
# financial-qa-10K (training)
# --------------------------------------------------------------------------- #

QA10K_REQUIRED = ("question", "answer", "context", "ticker")


def clean_qa10k(records: Iterable[dict[str, Any]]) -> tuple[list[QAExample], CleanReport]:
    """Validate and de-duplicate financial-qa-10K rows.

    Drops rows with an empty required field, and exact duplicates of
    (ticker, question, context). Ticker is upper-cased so the later
    split-by-company step groups correctly.
    """
    report = CleanReport()
    seen: set[tuple[str, str, str]] = set()
    examples: list[QAExample] = []

    for record in records:
        report.total += 1
        fields = {k: _text(record, k) for k in (*QA10K_REQUIRED, "filing")}

        missing = [k for k in QA10K_REQUIRED if not fields[k]]
        if missing:
            report.drop(f"empty_{missing[0]}")
            continue

        ticker = fields["ticker"].upper()
        key = (ticker, fields["question"], fields["context"])
        if key in seen:
            report.drop("duplicate")
            continue
        seen.add(key)

        examples.append(
            QAExample(
                question=fields["question"],
                answer=fields["answer"],
                context=fields["context"],
                ticker=ticker,
                filing=fields["filing"],
            )
        )

    report.kept = len(examples)
    return examples, report


def load_qa10k(path: Path) -> tuple[list[QAExample], CleanReport]:
    return clean_qa10k(read_jsonl(path))


# --------------------------------------------------------------------------- #
# FinanceBench (evaluation)
# --------------------------------------------------------------------------- #

FINANCEBENCH_REQUIRED = ("financebench_id", "question", "answer", "doc_name")


def _parse_evidence(raw: Any) -> tuple[Evidence, ...]:
    """FinanceBench stores evidence as a list of dicts; be tolerant of nulls."""
    if not isinstance(raw, list):
        return ()
    items: list[Evidence] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        text = _text(item, "evidence_text")
        if not text:
            continue
        items.append(
            Evidence(
                text=text,
                doc_name=_text(item, "evidence_doc_name"),
                page_num=_page_num(item.get("evidence_page_num")),
            )
        )
    return tuple(items)


def _page_num(value: Any) -> int | None:
    """Page numbers arrive as int or numeric string (zero-indexed); anything else is unknown."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def clean_financebench(
    records: Iterable[dict[str, Any]],
) -> tuple[list[FinanceBenchExample], CleanReport]:
    """Validate FinanceBench rows. Rows without evidence are dropped,
    because retrieval cannot be scored without it."""
    report = CleanReport()
    seen: set[str] = set()
    examples: list[FinanceBenchExample] = []

    for record in records:
        report.total += 1
        fields = {k: _text(record, k) for k in FINANCEBENCH_REQUIRED}

        missing = [k for k in FINANCEBENCH_REQUIRED if not fields[k]]
        if missing:
            report.drop(f"empty_{missing[0]}")
            continue
        if fields["financebench_id"] in seen:
            report.drop("duplicate")
            continue

        evidence = _parse_evidence(record.get("evidence"))
        if not evidence:
            report.drop("no_evidence")
            continue

        seen.add(fields["financebench_id"])
        examples.append(
            FinanceBenchExample(
                id=fields["financebench_id"],
                company=_text(record, "company"),
                doc_name=fields["doc_name"],
                question=fields["question"],
                answer=fields["answer"],
                question_type=_text(record, "question_type"),
                evidence=evidence,
                doc_type=_text(record, "doc_type").lower(),
            )
        )

    report.kept = len(examples)
    return examples, report


def load_financebench(path: Path) -> tuple[list[FinanceBenchExample], CleanReport]:
    return clean_financebench(read_jsonl(path))
