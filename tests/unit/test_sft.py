from __future__ import annotations

from finsight.data import QAExample
from finsight.data.sft import (
    SFTConfig,
    build_sft_examples,
    is_grounded,
    numbers_in,
    split_by_company,
)
from finsight.prompts import REFUSAL


def qa(ticker: str, i: int, answer: str | None = None, context: str | None = None) -> QAExample:
    return QAExample(
        question=f"{ticker} question {i}?",
        answer=answer or f"Answer {ticker} {i}.",
        context=context or f"Context passage {ticker} number {i} about segment results.",
        ticker=ticker,
        filing="2023_10K",
    )


def corpus() -> list[QAExample]:
    return [qa(t, i) for t in ("AAPL", "MSFT", "NVDA", "KO", "JPM") for i in range(6)]


# --------------------------------------------------------------------------- #
# grounding
# --------------------------------------------------------------------------- #


def test_numbers_in_normalises_commas() -> None:
    assert numbers_in("Revenue was $1,234.5 million in 2023") == ["1234.5", "2023"]


def test_is_grounded() -> None:
    assert is_grounded(qa("A", 1, answer="It was $1,200.", context="Sales of $1,200 in total"))
    assert not is_grounded(qa("A", 1, answer="It was $1,300.", context="Sales of $1,200"))
    assert is_grounded(qa("A", 1, answer="No numbers here.", context="Anything"))


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #


def test_split_by_company_has_no_ticker_overlap() -> None:
    train, val = split_by_company(corpus(), val_fraction=0.2, seed=1)
    assert {e.ticker for e in train}.isdisjoint({e.ticker for e in val})
    assert len(train) + len(val) == 30
    assert len({e.ticker for e in val}) == 1


def test_split_is_deterministic() -> None:
    a = split_by_company(corpus(), 0.4, seed=7)
    b = split_by_company(corpus(), 0.4, seed=7)
    assert a == b


def test_split_always_holds_out_at_least_one_ticker() -> None:
    _, val = split_by_company(corpus(), val_fraction=0.0, seed=1)
    assert val


# --------------------------------------------------------------------------- #
# example building
# --------------------------------------------------------------------------- #


def test_every_source_row_yields_one_answer_example() -> None:
    examples = build_sft_examples(corpus(), SFTConfig(refusal_fraction=0.0))
    assert len(examples) == 30
    assert {e.kind for e in examples} == {"answer"}


def test_answer_cites_the_gold_passage() -> None:
    for ex in build_sft_examples(corpus(), SFTConfig(refusal_fraction=0.0, seed=3)):
        system, user, assistant = ex.messages
        assert (system["role"], user["role"], assistant["role"]) == ("system", "user", "assistant")
        cited = int(assistant["content"].rsplit("[Source ", 1)[1].rstrip("]"))
        # the cited source must be the passage that belongs to this question
        question_id = user["content"].rsplit("QUESTION: ", 1)[1].split(" question ")
        ticker, num = question_id[0], question_id[1].rstrip("?")
        gold = f"Context passage {ticker} number {num} "
        block = user["content"].split(f"[Source {cited}]\n", 1)[1]
        assert block.startswith(gold)


def test_distractors_come_from_same_company() -> None:
    for ex in build_sft_examples(corpus(), SFTConfig(refusal_fraction=0.0)):
        assert ex.messages[1]["content"].count(f"Context passage {ex.ticker} ") == 3


def test_refusals_never_contain_the_gold_passage() -> None:
    examples = build_sft_examples(corpus(), SFTConfig(refusal_fraction=1.0))
    refusals = [e for e in examples if e.kind == "refusal"]
    assert len(refusals) == 30
    for ex in refusals:
        user = ex.messages[1]["content"]
        q = user.rsplit("QUESTION: ", 1)[1]
        ticker, num = q.split(" question ")[0], q.split(" question ")[1].rstrip("?")
        assert f"number {num} " not in user or ticker not in user.split("QUESTION")[0]
        assert ex.messages[2]["content"] == REFUSAL


def test_refusal_skipped_when_a_distractor_could_answer() -> None:
    # Two rows of the same company share the same number, so the "distractor"
    # actually answers the question: no refusal must be generated.
    rows = [
        qa("X", 1, answer="It was 42.", context="Units were 42 in the first segment."),
        qa("X", 2, answer="It was 42.", context="Also 42 units in the second segment."),
    ]
    examples = build_sft_examples(rows, SFTConfig(n_distractors=1, refusal_fraction=1.0))
    assert [e.kind for e in examples].count("refusal") == 0


def test_build_is_deterministic() -> None:
    cfg = SFTConfig(seed=5)
    assert build_sft_examples(corpus(), cfg) == build_sft_examples(corpus(), cfg)


def test_to_json_shape() -> None:
    ex = build_sft_examples(corpus()[:3], SFTConfig(refusal_fraction=0.0))[0]
    data = ex.to_json()
    assert set(data) == {"messages", "ticker", "kind"}
