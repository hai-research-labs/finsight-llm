"""Search-quality harness: does search return a passage that holds the answer?

Why (docs/engineering-log.md, 2026-12-23): the model answers 33 of 51 FinanceBench
number questions when given the right page, but 15 of 51 when it must search for
it, so search is the bottleneck. The earlier retrieval metric asked whether a
passage overlaps FinanceBench's evidence page by shared word sequences. It cannot
tell whether that passage shows the number, so a fix that put the year row back
into a table (2026-12-22) left it unchanged.

This harness measures what the model needs: **answer-bearing recall@k**, the share
of questions for which the top k passages show every number the answer is built
from. The numbers come from the company's own XBRL filing data (SEC company
facts), so no answer is labelled by hand:

- a lookup ("total revenue in FY2024") needs one number;
- a calculation ("operating margin") needs each of its operands.

A number counts as shown when a passage prints it as the filing does (millions
"383,285" or thousands "383,285,000") and also names the line item ("revenue",
"net sales"), the same test the training data and the held-out set use
(finsight.data.questions.find_value). Questions whose numbers are not printed in
any passage of the filing are excluded: no search could find them.

The harness then varies one setting at a time against a baseline (passage size,
overlap, statement-aware splitting, search method, table boost, k) and reports
each against the baseline with McNemar's exact test.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from finsight.data.questions import Item, find_value
from finsight.evals.heldout import heldout_question
from finsight.evals.scoring import mcnemar_p
from finsight.rag.index import Chunk, Embedder, Hit, HybridIndex, Vector, tokenize
from finsight.rag.parse import chunk_text, split_sections
from finsight.sec.facts import COMPUTED, METRICS

SearchMode = Literal["hybrid", "dense", "bm25", "weighted"]
Variant = Literal["plain", "casual", "typo", "typo_fixed", "everyday", "everyday2"]
VARIANTS: tuple[Variant, ...] = (
    "plain", "casual", "typo", "typo_fixed", "everyday", "everyday2",
)  # fmt: skip

# The item in plain words, without the report's own term where people avoid it.
EVERYDAY: dict[str, str] = {
    "revenue": "how much did {c} make in sales in {y}",
    "net_income": "how much profit did {c} make in {y} after all costs and taxes",
    "operating_income": "what was {c}s operating profit in {y}",
    "operating_cash_flow": "how much cash did {c} generate from operations in {y}",
    "capex": "how much did {c} spend on property and equipment in {y}",
    "rnd": "how much did {c} spend on r&d in {y}",
    "cash": "how much cash did {c} have at the end of {y}",
    "total_assets": "what were all of {c}s assets worth at the end of {y}",
    "operating_margin": "what percent of sales did {c} keep as operating profit in {y}",
    "net_margin": "what percent of sales did {c} keep as net profit in {y}",
    "revenue_growth": "by what percent did {c}s sales grow or shrink in {y}",
}
# A second set, written after the search vocabulary (rag.query) was fixed, to see how it
# does on phrases it was not written for. Do not tune the vocabulary on these.
EVERYDAY_UNSEEN: dict[str, str] = {
    "revenue": "how big were {c}s takings in {y}",
    "net_income": "did {c} make money in {y} and how much",
    "operating_income": "{c} profit before interest and tax {y}",
    "operating_cash_flow": "how much cash did day to day trading bring {c} in {y}",
    "capex": "{c} capital spending {y}",
    "rnd": "how big was {c}s research budget in {y}",
    "cash": "{c} cash balance {y}",
    "total_assets": "how large was {c}s balance sheet in {y}",
    "operating_margin": "how profitable were {c}s operations in {y}",
    "net_margin": "how many cents of profit did {c} make per dollar of sales in {y}",
    "revenue_growth": "did {c}s sales go up in {y} and by how much",
}


@dataclass(frozen=True)
class SearchConfig:
    """One point of the ablation grid. `name` labels the run."""

    name: str = "baseline"
    max_words: int = 300
    overlap_words: int = 50
    table_headers: bool = True
    mode: SearchMode = "hybrid"
    table_boost: float = 2.0
    dense_weight: float = 1.0  # "weighted" mode: weight of the dense ranking in the fusion
    figure_dense_weight: float = 0.0  # weight of the dense ranking for figure questions

    @property
    def chunking(self) -> tuple[int, int, bool]:
        """Settings that change the passages (and so need a new index)."""
        return (self.max_words, self.overlap_words, self.table_headers)


BASELINE = SearchConfig()

# One change at a time against the production settings, so each effect is separate.
DEFAULT_GRID: tuple[SearchConfig, ...] = (
    BASELINE,
    replace(BASELINE, name="words-150", max_words=150),
    replace(BASELINE, name="words-200", max_words=200),
    replace(BASELINE, name="words-450", max_words=450),
    replace(BASELINE, name="words-600", max_words=600),
    replace(BASELINE, name="overlap-0", overlap_words=0),
    replace(BASELINE, name="overlap-100", overlap_words=100),
    replace(BASELINE, name="no-statement-split", table_headers=False),
    replace(BASELINE, name="dense-only", mode="dense"),
    replace(BASELINE, name="keyword-only", mode="bm25"),
    replace(BASELINE, name="no-table-boost", table_boost=0.0),
    replace(BASELINE, name="dense-weight-0.5", mode="weighted", dense_weight=0.5),
    replace(BASELINE, name="dense-weight-0.25", mode="weighted", dense_weight=0.25),
    replace(BASELINE, name="figures-hybrid", figure_dense_weight=1.0),
)


def config_by_name(names: Iterable[str]) -> list[SearchConfig]:
    known = {c.name: c for c in DEFAULT_GRID}
    missing = [n for n in names if n not in known]
    if missing:
        raise ValueError(f"unknown config(s) {missing}; choose from {sorted(known)}")
    return [known[n] for n in names]


def filing_passages(
    ticker: str, company: str, fiscal_year: int, text: str, cfg: SearchConfig
) -> list[Chunk]:
    """The filing's passages under `cfg`'s chunking (as finsight.rag.filings does)."""
    out = []
    for section in split_sections(text):
        label = f"Item {section.item}. {section.title}" if section.item else section.title
        pieces = chunk_text(
            section.text,
            max_words=cfg.max_words,
            overlap_words=cfg.overlap_words,
            table_headers=cfg.table_headers,
        )
        for i, piece in enumerate(pieces):
            cid = f"{ticker}-{fiscal_year}-{section.item or 'doc'}-{i}"
            out.append(Chunk(cid, ticker, company, fiscal_year, label, piece))
    return out


class ModeIndex(HybridIndex):
    """HybridIndex whose search can use one of its two rankings alone (for the ablation)."""

    mode: SearchMode = "hybrid"
    dense_weight: float = 1.0

    def search(
        self,
        query: str,
        k: int = 4,
        tickers: Iterable[str] | None = None,
        year: int | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
        keyword_query: str | None = None,
        table_boost: float = 0.0,
        dense_weight: float = 1.0,
    ) -> list[Hit]:
        candidates = max(candidates, k)
        if self.mode == "weighted":
            dense_weight = self.dense_weight
        if self.mode == "dense":
            keyword_query, dense_weight = "\u0000", 1.0  # no token: BM25 ranks nothing
        hits = super().search(
            query, 2 * candidates if self.mode == "bm25" else k, tickers, year,
            candidates, rrf_k, keyword_query, table_boost, dense_weight,
        )  # fmt: skip
        if self.mode != "bm25":
            return hits
        # The fused list holds BM25's top `candidates`, so re-sorting it by BM25
        # gives BM25's own top k.
        assert self._bm25 is not None
        scores = np.asarray(self._bm25.get_scores(tokenize(keyword_query or query)))
        if table_boost:
            scores = scores * (1 + table_boost * np.minimum(self._density, 0.5) / 0.5)
        pos = {c.id: i for i, c in enumerate(self.chunks)}
        ranked = sorted(hits, key=lambda h: -scores[pos[h.chunk.id]])
        return [h for h in ranked if scores[pos[h.chunk.id]] > 0][:k]


# ---- questions ----------------------------------------------------------------------


def label_of(key: str) -> str:
    return METRICS[key].label if key in METRICS else COMPUTED[key].label


def casual_question(company: str, key: str, year: int) -> str:
    """How people type it: lowercase, no possessive, no statement named."""
    return f"{company.lower()} {label_of(key)} {year}"


def misspell(word: str) -> str:
    """Drop the second-last letter: "revenue" -> "revene", "margin" -> "margn"."""
    return word[:-2] + word[-1] if len(word) >= 5 else word


def typo_question(company: str, key: str, year: int) -> str:
    """The casual question with the longest word of the line item misspelt."""
    label = label_of(key)
    longest = max(re.findall(r"[a-z]+", label), key=len)
    return casual_question(company, key, year).replace(longest, misspell(longest), 1)


def question_for(variant: Variant, company: str, key: str, year: int) -> str:
    if variant == "plain":
        return heldout_question(company, key, year)
    if variant == "casual":
        return casual_question(company, key, year)
    if variant in ("everyday", "everyday2"):
        phrases = EVERYDAY if variant == "everyday" else EVERYDAY_UNSEEN
        return phrases[key].format(c=company.lower(), y=year)
    return typo_question(company, key, year)  # "typo_fixed" is corrected by the caller


# ---- scoring -------------------------------------------------------------------------


def answer_rank(chunks: Sequence[str], item: Item) -> int | None:
    """1-based rank by which every operand of `item` has been shown, or None.

    For a calculation the answer needs all its operands, so the rank is the
    position of the last operand to appear: answer-bearing at k means rank <= k."""
    worst = 0
    for value, keywords in zip(item.values, item.keywords, strict=True):
        found = find_value(chunks, value, keywords)
        if found is None:
            return None
        worst = max(worst, found.source)
    return worst


def findable(chunks: Sequence[str], item: Item) -> bool:
    """Every operand is printed somewhere in the filing (else no search can win)."""
    return answer_rank(chunks, item) is not None


def recall(ranks: Sequence[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def compare(
    base: Sequence[int | None], other: Sequence[int | None], k: int
) -> dict[str, float | int]:
    """Paired comparison at k: questions only one side gets, and McNemar's p."""
    if len(base) != len(other):
        raise ValueError("runs cover different questions")
    a = [r is not None and r <= k for r in base]
    b = [r is not None and r <= k for r in other]
    only_base = sum(x and not y for x, y in zip(a, b, strict=True))
    only_other = sum(y and not x for x, y in zip(a, b, strict=True))
    return {
        "only_baseline": only_base,
        "only_this": only_other,
        "mcnemar_p": round(mcnemar_p(only_base, only_other), 4),
    }


# ---- running one configuration ---------------------------------------------------------


@dataclass(frozen=True)
class Filing:
    ticker: str
    company: str  # EDGAR name, as the library stores it
    fiscal_year: int
    text: str  # plain text of the 10-K (finsight.rag.parse.html_to_text)


@dataclass(frozen=True)
class Question:
    id: str
    ticker: str
    company: str  # short name used in questions ("Applied Materials")
    year: int
    key: str
    kind: str  # lookup | calc | multi
    item: Item


def questions_for(filing: Filing, facts: dict[tuple[str, int], float]) -> list[Question]:
    """Every XBRL-backed question about the filing's year and the year before."""
    from finsight.data.questions import items_for
    from finsight.evals.heldout import question_kind
    from finsight.rag.retriever import _short_name

    company = _short_name(filing.company).rstrip(" &").title()
    out = []
    for year in (filing.fiscal_year, filing.fiscal_year - 1):
        for item in items_for(company, facts, year):
            out.append(
                Question(
                    f"{filing.ticker}-{year}-{item.key}", filing.ticker, company, year,
                    item.key, question_kind(item.key), item,
                )
            )  # fmt: skip
    return out


class CachedEmbedder:
    """Wraps an embedder so passages and queries shared by several configurations
    are embedded once (most passages are identical across the overlap settings)."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.name = inner.name
        self._passages: dict[str, Vector] = {}
        self._queries: dict[str, Vector] = {}

    def embed_passages(self, texts: Sequence[str]) -> Vector:
        todo = [t for t in dict.fromkeys(texts) if t not in self._passages]
        if todo:
            for t, v in zip(todo, self.inner.embed_passages(todo), strict=True):
                self._passages[t] = v
        return np.vstack([self._passages[t] for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> Vector:
        if text not in self._queries:
            self._queries[text] = self.inner.embed_query(text)
        return self._queries[text]


def run_config(
    cfg: SearchConfig,
    filings: Sequence[Filing],
    questions: Sequence[Question],
    embedder: Embedder,
    variants: Sequence[Variant] = ("plain",),
    max_k: int = 8,
) -> list[dict[str, object]]:
    """Search every question under `cfg`; one result row per question and variant."""
    from finsight.rag.normalize import correct_spelling, name_words
    from finsight.rag.retriever import (
        LibraryRetriever,
        detect_tickers,
        name_variants,
    )

    chunks = [
        c for f in filings for c in filing_passages(f.ticker, f.company, f.fiscal_year, f.text, cfg)
    ]
    index = ModeIndex.build(chunks, embedder)
    assert isinstance(index, ModeIndex)
    index.mode = cfg.mode
    index.dense_weight = cfg.dense_weight
    retriever = LibraryRetriever(
        index, k=max_k, table_boost=cfg.table_boost, figure_dense_weight=cfg.figure_dense_weight
    )
    companies = index.companies
    keep = name_words([*companies, *companies.values()])
    names = [v for t, c in companies.items() for v in name_variants(t, c) if " " not in v]
    by_ticker: dict[str, list[str]] = {}
    for c in chunks:
        by_ticker.setdefault(c.ticker, []).append(c.text)

    rows: list[dict[str, object]] = []
    for q in questions:
        in_filing = findable(by_ticker.get(q.ticker, []), q.item)
        for variant in variants:
            if variant.startswith("everyday") and q.key not in EVERYDAY:
                continue
            base_variant: Variant = "typo" if variant == "typo_fixed" else variant
            text = question_for(base_variant, q.company, q.key, q.year)
            if variant == "typo_fixed":
                text, _ = correct_spelling(text, keep, names)
            hits = retriever.search(text, None, k=max_k)
            top = [h.chunk.text for h in hits]
            rows.append(
                {
                    "config": cfg.name,
                    "id": q.id,
                    "variant": variant,
                    "ticker": q.ticker,
                    "kind": q.kind,
                    "question": text,
                    "in_filing": in_filing,
                    "company_detected": q.ticker in detect_tickers(text, companies),
                    "rank": answer_rank(top, q.item),
                    "words_top4": sum(len(t.split()) for t in top[:4]),
                }
            )
    return rows


def summarize_rows(
    rows: Sequence[dict[str, object]], ks: Sequence[int] = (1, 2, 4, 8)
) -> dict[str, float | int]:
    ranks = [r["rank"] for r in rows]
    out: dict[str, float | int] = {"n": len(rows)}
    for k in ks:
        out[f"recall@{k}"] = round(recall(ranks, k), 4)  # type: ignore[arg-type]
    if rows:
        detected = sum(bool(r["company_detected"]) for r in rows)
        out["company_detected"] = round(detected / len(rows), 4)
        out["avg_words_top4"] = round(sum(int(r["words_top4"]) for r in rows) / len(rows))  # type: ignore[call-overload]
    return out
