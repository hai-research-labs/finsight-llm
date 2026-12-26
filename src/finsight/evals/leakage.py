"""Has a test question been seen before? Compared with everything a model was trained on.

A test measures nothing if its answers were in the training data. Four things are compared,
each strict enough alone for most cases, together also for a company that changed its name,
its ticker or its SEC number:

- the company, by SEC number, ticker and name (earlier names too),
- the report, by its number at the SEC,
- the question, word for word,
- the figure: a training text that names the company and holds the same figure.

scripts/build_breakdown.py stops when any count is not zero.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from finsight.evals.breakdown import Question
from finsight.rag.retriever import short_name


@dataclass
class Seen:
    """Companies and texts that a model, or the people who tuned it, have already used."""

    tickers: set[str] = field(default_factory=set)
    ciks: set[int] = field(default_factory=set)
    names: set[str] = field(default_factory=set)  # as short_name gives them
    accessions: set[str] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)  # training examples, questions included

    def __post_init__(self) -> None:
        self._lower: list[str] | None = None

    def company(self, ticker: str, cik: int, names: Iterable[str]) -> bool:
        return (
            ticker in self.tickers
            or cik in self.ciks
            or any(short_name(name) in self.names for name in names)
        )

    def _texts_with(self, words: str) -> list[str]:
        if self._lower is None:
            self._lower = [_plain(text) for text in self.texts]
        return [text for text in self._lower if words in text]

    def repeated_questions(self, questions: Sequence[Question]) -> list[Question]:
        return [q for q in questions if self._texts_with(_plain(q.question))]

    def repeated_figures(self, questions: Sequence[Question]) -> list[Question]:
        """Questions whose company and figure stand together in one training text.

        Figures of fewer than four digits are not compared: "12" stands in every text."""
        about = {
            company: self._texts_with(_plain(company)) for company in {q.company for q in questions}
        }
        out = []
        for question in questions:
            printed = {p for value in question.answers for p in _printed(value)}
            if printed and any(
                re.search(rf"(?<![\d.,])(?:{'|'.join(map(re.escape, printed))})(?![\d,]*\d)", text)
                for text in about[question.company]
            ):
                out.append(question)
        return out


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'")).lower()


def _printed(value: float) -> set[str]:
    """How a report may print a figure: in dollars, thousands or millions, with one decimal."""
    out = set()
    for scale in (1.0, 1e3, 1e6):
        scaled = abs(value) / scale
        for text in (f"{scaled:,.0f}", f"{scaled:,.1f}"):
            exact = abs(float(text.replace(",", "")) - scaled) < 1e-6 * max(scaled, 1.0)
            if exact and len(re.sub(r"\D", "", text).strip("0")) >= 4:
                out.add(text)
    return out


def report(questions: Sequence[Question], accessions: Iterable[str], seen: Seen) -> dict[str, int]:
    """How many of each were seen before. All must be zero."""
    return {
        "companies": len({q.ticker for q in questions} & seen.tickers),
        "reports": len(set(accessions) & seen.accessions),
        "questions": len(seen.repeated_questions(questions)),
        "figures": len(seen.repeated_figures(questions)),
    }
