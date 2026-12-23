"""Search-quality harness (finsight.search_eval): scoring, question variants, ablations."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from finsight.data.sft_v2 import METRICS, Item
from finsight.rag.index import Chunk, HybridIndex, Vector, tokenize
from finsight.search_eval import (
    BASELINE,
    DEFAULT_GRID,
    CachedEmbedder,
    Filing,
    ModeIndex,
    SearchConfig,
    answer_rank,
    casual_question,
    compare,
    config_by_name,
    filing_passages,
    misspell,
    questions_for,
    recall,
    run_config,
    summarize_rows,
    typo_question,
)


class HashEmbedder:
    name = "hash-64"

    def __init__(self) -> None:
        self.passage_calls = 0

    def _vec(self, text: str) -> Vector:
        v = np.zeros(64, dtype=np.float32)
        for tok in tokenize(text):
            v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 64] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def embed_passages(self, texts: Sequence[str]) -> Vector:
        self.passage_calls += len(texts)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> Vector:
        return self._vec(text)


REV = METRICS["revenue"].keywords
OPI = METRICS["operating_income"].keywords
MARGIN = Item("operating_margin", "q", (7_654e6, 26_517e6), (OPI, REV))

TEXT = "\n".join(
    [
        "ITEM 1. BUSINESS",
        "Widgetco designs industrial widgets for factories around the world.",
        *[f"Our widget line number {i} serves customers in many markets." for i in range(40)],
        "ITEM 7. MANAGEMENT'S DISCUSSION AND ANALYSIS",
        "Total revenue decreased slightly as demand for widgets softened.",
        "ITEM 8. FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA",
        "CONSOLIDATED STATEMENTS OF OPERATIONS",
        "(in millions) | 2024 | 2023",
        "Total revenue | 26,517 | 26,640",
        "Cost of revenue | 12,000 | 11,900",
        "Operating income | 7,654 | 7,320",
        "Net income | 5,500 | 5,400",
    ]
)
FILING = Filing("WDG", "WIDGETCO INC", 2024, TEXT)
FACTS = {
    ("revenue", 2024): 26_517e6,
    ("revenue", 2023): 26_640e6,
    ("operating_income", 2024): 7_654e6,
    ("operating_income", 2023): 7_320e6,
    ("net_income", 2024): 5_500e6,
}


def test_answer_rank_is_the_rank_of_the_last_operand_shown() -> None:
    chunks = ["Operating income | 7,654", "nothing here", "Total revenue | 26,517"]
    assert answer_rank(chunks, MARGIN) == 3
    assert answer_rank(chunks[:2], MARGIN) is None  # revenue never shown
    # A number without its line item does not count: "26,517" alone could be anything.
    assert answer_rank(["Operating income | 7,654 and 26,517"], MARGIN) is None


def test_recall_and_paired_comparison() -> None:
    base = [1, 3, None, 5]
    other = [1, None, 2, 5]
    assert recall(base, 4) == 0.5
    assert recall(other, 4) == 0.5
    vs = compare(base, other, 4)
    assert (vs["only_baseline"], vs["only_this"]) == (1, 1)
    assert vs["mcnemar_p"] == 1.0


def test_question_variants() -> None:
    assert casual_question("Widgetco", "revenue", 2024) == "widgetco total revenue 2024"
    assert misspell("revenue") == "revenu"[:-1] + "e"
    assert typo_question("Widgetco", "revenue", 2024) == "widgetco total revene 2024"
    assert typo_question("Widgetco", "operating_margin", 2024) == "widgetco operatig margin 2024"


def test_questions_cover_the_filing_year_and_the_year_before() -> None:
    qs = questions_for(FILING, FACTS)
    keys = {(q.year, q.key) for q in qs}
    assert {(2024, "revenue"), (2023, "revenue"), (2024, "operating_margin")} <= keys
    assert all(q.company == "Widgetco" for q in qs)


def test_grid_changes_one_setting_at_a_time() -> None:
    assert DEFAULT_GRID[0] == BASELINE
    base = BASELINE.__dict__
    for cfg in [c for c in DEFAULT_GRID[1:] if not c.name.startswith("combo-")]:
        changed = {k for k, v in cfg.__dict__.items() if k != "name" and base[k] != v}
        assert len(changed) == 1 or changed == {"mode", "dense_weight"}, cfg.name
    assert [c.name for c in config_by_name(["words-150"])] == ["words-150"]


def test_statement_split_keeps_the_year_row_with_the_numbers() -> None:
    small = SearchConfig(max_words=20)
    split = filing_passages("WDG", "WIDGETCO INC", 2024, TEXT, small)
    table = [c.text for c in split if "Operating income | 7,654" in c.text]
    assert table and "2024 | 2023" in table[0]


def test_cached_embedder_embeds_each_passage_once() -> None:
    inner = HashEmbedder()
    cached = CachedEmbedder(inner)
    cached.embed_passages(["a b", "c d", "a b"])
    cached.embed_passages(["a b", "e f"])
    assert inner.passage_calls == 3


def test_mode_index_dense_and_keyword_only() -> None:
    chunks = [
        Chunk("1", "WDG", "WIDGETCO INC", 2024, "s", "total revenue 26,517"),
        Chunk("2", "WDG", "WIDGETCO INC", 2024, "s", "widgets for factories"),
        *[Chunk(f"f{i}", "WDG", "WIDGETCO INC", 2024, "s", f"filler {i}") for i in range(5)],
    ]
    index = ModeIndex.build(chunks, HashEmbedder())
    assert isinstance(index, ModeIndex)
    index.mode = "bm25"
    assert [h.chunk.id for h in index.search("total revenue", k=2)] == ["1"]  # BM25 > 0 only
    index.mode = "dense"
    assert len(index.search("total revenue", k=3)) == 3  # dense ranks every passage
    index.mode, index.dense_weight = "weighted", 1.0
    hybrid = [h.chunk.id for h in HybridIndex.search(index, "total revenue", k=4)]
    assert [h.chunk.id for h in index.search("total revenue", k=4)] == hybrid  # 1.0 = production
    index.dense_weight = 0.0
    assert index.search("total revenue", k=1)[0].chunk.id == "1"  # keyword ranking decides


def test_run_config_finds_the_answer_for_each_variant() -> None:
    qs = [q for q in questions_for(FILING, FACTS) if q.key in ("revenue", "operating_margin")]
    rows = run_config(
        BASELINE, [FILING], qs, CachedEmbedder(HashEmbedder()),
        ("plain", "casual", "typo", "typo_fixed"),
    )  # fmt: skip
    assert len(rows) == 4 * len(qs)
    assert all(r["in_filing"] for r in rows)
    assert all(r["company_detected"] for r in rows)
    fixed = [r for r in rows if r["variant"] == "typo_fixed"]
    assert all("revene" not in str(r["question"]) for r in fixed)
    summary = summarize_rows([r for r in rows if r["variant"] == "plain"])
    assert summary["recall@8"] == 1.0


def test_statement_words_name_the_statement() -> None:
    from finsight.rag.query import expand_keywords_statements

    assert "statements of operations" in expand_keywords_statements("costco net income 2023")
    assert "balance sheets" in expand_keywords_statements("costco total assets 2023")
    plain = "Using the income statement, how much revenue did Costco report?"
    assert "statements of operations income\n" not in expand_keywords_statements(plain)
