"""Reproduce the numbers in docs/data.md.

    uv run python eda/data_stats.py

Word counts are used as a tokenizer-free proxy (1 word ~ 1.3 Llama tokens).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

from finsight.data import load_financebench, load_qa10k
from finsight.data.sft import is_grounded, numbers_in
from finsight.paths import FINANCEBENCH_RAW, QA10K_RAW

# FinanceBench uses company names; financial-qa-10K uses tickers.
FINANCEBENCH_TICKERS = {
    "3M": "MMM", "AES Corporation": "AES", "AMD": "AMD", "Activision Blizzard": "ATVI",
    "Adobe": "ADBE", "Amazon": "AMZN", "Amcor": "AMCR", "American Express": "AXP",
    "American Water Works": "AWK", "Best Buy": "BBY", "Block": "SQ", "Boeing": "BA",
    "CVS Health": "CVS", "Coca-Cola": "KO", "Corning": "GLW", "Costco": "COST",
    "Foot Locker": "FL", "General Mills": "GIS", "JPMorgan": "JPM",
    "Johnson & Johnson": "JNJ", "Kraft Heinz": "KHC", "Lockheed Martin": "LMT",
    "MGM Resorts": "MGM", "Microsoft": "MSFT", "Netflix": "NFLX", "Nike": "NKE",
    "Paypal": "PYPL", "PepsiCo": "PEP", "Pfizer": "PFE", "Ulta Beauty": "ULTA",
    "Verizon": "VZ", "Walmart": "WMT",
}  # fmt: skip


def quantiles(values: Sequence[int]) -> str:
    xs = sorted(values)
    n = len(xs)
    return f"median {xs[n // 2]}, p90 {xs[int(n * 0.9)]}, max {xs[-1]}"


def words(text: str) -> int:
    return len(text.split())


def main() -> None:
    qa, qa_report = load_qa10k(QA10K_RAW)
    fb, fb_report = load_financebench(FINANCEBENCH_RAW)

    print("## financial-qa-10K (training)")
    print(f"- rows: {qa_report.summary()}")
    tickers = Counter(e.ticker for e in qa)
    print(f"- tickers: {len(tickers)}, rows per ticker {quantiles(list(tickers.values()))}")
    print(f"- filings: {dict(Counter(e.filing for e in qa))}")
    for field in ("question", "answer", "context"):
        print(f"- {field} words: {quantiles([words(getattr(e, field)) for e in qa])}")
    with_numbers = [e for e in qa if numbers_in(e.answer)]
    grounded = sum(is_grounded(e) for e in with_numbers)
    print(f"- answers containing a number: {len(with_numbers) / len(qa):.0%}")
    print(f"- of those, all numbers found in context: {grounded / len(with_numbers):.1%}")
    print(f"- ungrounded rows dropped for training: {len(qa) - sum(map(is_grounded, qa))}")

    print("\n## FinanceBench open sample (evaluation)")
    print(f"- rows: {fb_report.summary()}")
    print(
        f"- companies: {len({e.company for e in fb})}, documents: {len({e.doc_name for e in fb})}"
    )
    print(f"- question types: {dict(Counter(e.question_type for e in fb))}")
    print(f"- question words: {quantiles([words(e.question) for e in fb])}")
    print(f"- answer words: {quantiles([words(e.answer) for e in fb])}")
    ev_words = [sum(words(ev.text) for ev in e.evidence) for e in fb]
    print(f"- evidence words per question: {quantiles(ev_words)}")
    print(f"- evidence passages per question: {dict(Counter(len(e.evidence) for e in fb))}")

    overlap = sorted(c for c, t in FINANCEBENCH_TICKERS.items() if t in tickers)
    print(f"\n## Company overlap: {len(overlap)} of {len(FINANCEBENCH_TICKERS)}")
    print(", ".join(overlap))


if __name__ == "__main__":
    main()
