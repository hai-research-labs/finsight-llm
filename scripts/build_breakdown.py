"""Build the questions on segments, regions and the management discussion (evals/breakdown.py).

    $env:SEC_EDGAR_USER_AGENT="Your Name you@example.com"
    uv run python scripts/build_breakdown.py development   # the known test companies
    uv run python scripts/build_breakdown.py final         # once: new companies, sealed

`development` writes data/eval/breakdown/questions.jsonl, filings.json and stats.json. It is
for finding faults, so it may be read. Downloaded reports are kept in data/reports/.

`final` picks companies at random that no model, test or library here has used, builds the
questions in other words, and writes them to data/eval/breakdown-final.zip without showing
any of them. It prints and saves only counts and the file's SHA-256 (docs/final-test.json).
The hash is published before any result, so a later change of the file would show. Nobody
opens the file until the release is ready; the random number that chose the companies is in it.

Both stop if a company, report, question or figure was in the training data (evals/leakage.py).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import secrets
import sys
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any

from finsight.data.companies import (
    FINANCEBENCH_TICKERS,
    HELDOUT_TICKERS,
    TRAIN_TICKERS,
    VAL_TICKERS,
)
from finsight.evals import leakage
from finsight.evals.breakdown import (
    Kind,
    Question,
    Wording,
    company_name,
    discussion_questions,
    part_questions,
    read_discussion,
    sample,
)
from finsight.paths import DATA_DIR, PROCESSED_DIR, PROJECT_ROOT, QA10K_RAW
from finsight.rag.retriever import short_name
from finsight.sec.edgar import EdgarClient, EdgarError, FilingRef
from finsight.sec.inline import labels, read_facts

REPORTS_DIR = DATA_DIR / "reports"
OUT_DIR = DATA_DIR / "eval" / "breakdown"
SEALED = DATA_DIR / "eval" / "breakdown-final.zip"
RECORD = PROJECT_ROOT / "docs" / "final-test.json"

PER_COMPANY: dict[Wording, dict[Kind, int]] = {
    "development": {"part": 8, "ambiguous": 4, "discussion": 10},
    "final": {"part": 7, "ambiguous": 2, "discussion": 4},
}
# The final test. Fixed here before any company is picked.
CHOOSE_FROM = 1500  # the largest companies on the SEC's list
FILED_FROM = "2026-04-01"  # newer than any report the models here were trained on
FIRST_10K_BEFORE = "2022"  # a young SEC number may be an old company under a new one
MIN_COMPANIES = 40
MIN_QUESTIONS = 500
MIN_PER_COMPANY = 4
MAX_FAILED = 25  # then the network or the SEC is the problem, not a report


def questions_of(
    ticker: str,
    title: str,
    fiscal_year: int,
    page: str,
    words: dict[str, Any],
    wording: Wording,
    seed: str,
) -> list[Question]:
    company = company_name(title)
    facts, discussion, names = read_facts(page), read_discussion(page), labels(words)
    found = part_questions(ticker, company, fiscal_year, facts, names, wording)
    found += discussion_questions(
        ticker,
        company,
        fiscal_year,
        discussion.figures,
        facts,
        discussion.statement_rows | {name.lower() for name in names.values()},
        wording,
    )
    return sample(found, PER_COMPANY[wording], f"{seed}-{ticker}")


def rows_of(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def training_data() -> leakage.Seen:
    """What the models were trained and validated on, from the files on this computer."""
    seen = leakage.Seen(tickers=set(TRAIN_TICKERS) | VAL_TICKERS)
    files = [*sorted(PROCESSED_DIR.glob("sft_*.jsonl")), QA10K_RAW]
    missing = [f for f in (PROCESSED_DIR / "sft_sw_train.jsonl", QA10K_RAW) if not f.exists()]
    if missing:
        sys.exit(f"The training data is needed to compare with it, but is missing: {missing}")
    for file in files:
        for row in rows_of(file):
            seen.tickers.add(row["ticker"])
            parts = [m["content"] for m in row.get("messages", []) if m["role"] != "system"]
            seen.texts.append("\n".join(parts or [row["question"], row["answer"], row["context"]]))
    for filings in DATA_DIR.glob("sft_*/filings.json"):
        known: dict[str, dict[str, Any]] = json.loads(filings.read_text("utf-8"))
        seen.accessions |= {f["accession"] for f in known.values()}
        seen.names |= {short_name(f["company"]) for f in known.values()}
    return seen


def everything_used(seen: leakage.Seen, client: EdgarClient) -> leakage.Seen:
    """Also the companies of the tests and of the library, for the final test."""
    seen.tickers |= set(HELDOUT_TICKERS) | set(FINANCEBENCH_TICKERS.values())
    seen.names |= {short_name(name) for name in FINANCEBENCH_TICKERS}
    library = DATA_DIR / "library" / "index" / "chunks.jsonl"
    if not library.exists():
        sys.exit(f"The library is needed to leave its companies out, but is missing: {library}")
    seen.tickers |= {row["ticker"] for row in rows_of(library)}
    for ticker in sorted(seen.tickers):
        try:
            cik, name = client.lookup(ticker)
        except EdgarError:
            continue  # no longer listed; its name and its ticker are still compared
        seen.ciks.add(cik)
        seen.names.add(short_name(name))
    return seen


def stop_if_seen(questions: list[Question], accessions: list[str], seen: leakage.Seen) -> None:
    counts = leakage.report(questions, accessions, seen)
    print(f"seen in the training data ({len(seen.texts):,} examples): {counts}")
    if any(counts.values()):
        sys.exit("Stopped: the test overlaps with the training data. Nothing was written.")


def summary(questions: list[Question]) -> dict[str, Any]:
    return {
        "questions": len(questions),
        "companies": len({q.ticker for q in questions}),
        "by_kind": dict(sorted(Counter(q.kind for q in questions).items())),
    }


# ---- development ------------------------------------------------------------------------


def cached_report(client: EdgarClient | None, ticker: str, fiscal_year: int) -> bool:
    """Whether the report is on disk; it is downloaded first if a client is given."""
    page, words = REPORTS_DIR / f"{ticker}.htm.gz", REPORTS_DIR / f"{ticker}.labels.json.gz"
    if (page.exists() and words.exists()) or client is None:
        return page.exists() and words.exists()
    ref = client.find_10k(ticker, fiscal_year)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    page.write_bytes(gzip.compress(client.fetch_html(ref).encode("utf-8")))
    words.write_bytes(gzip.compress(json.dumps(client.fetch_labels(ref)).encode("utf-8")))
    return True


def from_disk(filing: tuple[str, str, int], seed: str) -> list[Question]:
    ticker, title, fiscal_year = filing
    page = gzip.decompress((REPORTS_DIR / f"{ticker}.htm.gz").read_bytes()).decode("utf-8")
    words = json.loads(gzip.decompress((REPORTS_DIR / f"{ticker}.labels.json.gz").read_bytes()))
    return questions_of(ticker, title, fiscal_year, page, words, "development", seed)


def build_development(seed: str) -> None:
    filings = json.loads((DATA_DIR / "heldout" / "filings.json").read_text("utf-8"))
    contact = os.environ.get("SEC_EDGAR_USER_AGENT", "")
    client = EdgarClient(contact) if contact else None
    ready = {t: f for t, f in filings.items() if cached_report(client, t, int(f["fiscal_year"]))}
    if len(ready) < len(filings):
        sys.exit(f"{len(filings) - len(ready)} reports are missing; set SEC_EDGAR_USER_AGENT")
    print(f"reading {len(ready)} reports")
    jobs = [(t, str(f["company"]), int(f["fiscal_year"])) for t, f in ready.items()]
    with ProcessPoolExecutor(max_workers=4) as pool:
        questions = [q for some in pool.map(partial(from_disk, seed=seed), jobs) for q in some]

    stop_if_seen(questions, [f["accession"] for f in ready.values()], training_data())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "questions.jsonl").write_text(as_jsonl(questions), "utf-8")
    (OUT_DIR / "filings.json").write_text(json.dumps(ready, indent=2) + "\n", "utf-8")
    (OUT_DIR / "stats.json").write_text(json.dumps(summary(questions), indent=2) + "\n", "utf-8")
    print(json.dumps(summary(questions), indent=2))
    print(f"saved in {OUT_DIR}")


def as_jsonl(questions: list[Question]) -> str:
    return "".join(json.dumps(q.row(), ensure_ascii=False) + "\n" for q in questions)


# ---- the final test ---------------------------------------------------------------------


def new_report(
    client: EdgarClient, seen: leakage.Seen, company: tuple[str, int, str]
) -> FilingRef | None:
    """The company's latest 10-K, if the company is new to us and the report recent enough."""
    ticker, cik, name = company
    if seen.company(ticker, cik, [name]):
        return None
    history = client.history(cik)
    if seen.company(ticker, cik, history.former_names):
        return None
    if history.latest < FILED_FROM or not history.first or history.first >= FIRST_10K_BEFORE:
        return None
    return client.find_10k(ticker)


def build_final() -> None:
    """Prints no company, question or answer, also not in an error message."""
    if SEALED.exists() or RECORD.exists():
        sys.exit("The final test exists already. It is made once and not replaced.")
    client = EdgarClient(os.environ.get("SEC_EDGAR_USER_AGENT", ""))
    training = training_data()
    print("listing the companies that were used before")
    seen = everything_used(training, client)
    seed = secrets.token_hex(16)
    candidates = client.largest(CHOOSE_FROM)
    random.Random(seed).shuffle(candidates)

    questions: list[Question] = []
    filings: list[FilingRef] = []
    passed_over = failed = 0
    for company in candidates:
        if len(filings) >= MIN_COMPANIES and len(questions) >= MIN_QUESTIONS:
            break
        ref, found = None, []
        try:
            ref = new_report(client, seen, company)
            if ref:
                page, words = client.fetch_html(ref), client.fetch_labels(ref)
                found = questions_of(
                    ref.ticker, ref.company, ref.fiscal_year, page, words, "final", seed
                )
        except Exception as error:  # only its kind is shown: the text could name the company
            failed += 1
            print(f"a report could not be read ({type(error).__name__})")
            if failed >= MAX_FAILED:
                sys.exit("Too many errors. Nothing was written, so it can be run again.")
        if (
            ref is None
            or len(found) < MIN_PER_COMPANY
            or any(leakage.report(found, [ref.accession], training).values())
        ):
            passed_over += 1
            if passed_over % 10 == 0:
                print(f"still searching, {passed_over} companies passed over")
            continue
        questions += found
        filings.append(ref)
        print(
            f"{len(filings)} companies, {len(questions)} questions "
            f"({passed_over} passed over, {failed} of them with an error)"
        )
    if len(filings) < MIN_COMPANIES or len(questions) < MIN_QUESTIONS:
        sys.exit("Too few companies or questions. Nothing was written.")
    stop_if_seen(questions, [f.accession for f in filings], training)

    SEALED.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SEALED, "w", zipfile.ZIP_DEFLATED) as sealed:
        sealed.writestr("questions.jsonl", as_jsonl(questions))
        sealed.writestr("filings.json", json.dumps([asdict(f) for f in filings], indent=2))
        sealed.writestr("random-number.txt", seed)
    record = {
        "sha256": hashlib.sha256(SEALED.read_bytes()).hexdigest(),
        "sealed": datetime.now(UTC).date().isoformat(),
        **summary(questions),
        "rules": {
            "chosen_from_largest": CHOOSE_FROM,
            "filed_from": date.fromisoformat(FILED_FROM).isoformat(),
            "first_10k_before": FIRST_10K_BEFORE,
            "per_company": PER_COMPANY["final"],
        },
    }
    RECORD.write_text(json.dumps(record, indent=2) + "\n", "utf-8")
    print(json.dumps(record, indent=2))
    print("Sealed. Please do not open the file; keep a copy of it in a safe place.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("set", choices=("development", "final"))
    parser.add_argument("--seed", default="42", help="only for the development set")
    args = parser.parse_args()
    if args.set == "final":
        build_final()
    else:
        build_development(args.seed)


if __name__ == "__main__":
    main()
