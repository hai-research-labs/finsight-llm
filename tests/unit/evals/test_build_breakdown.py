"""scripts/build_breakdown.py final: it runs once and shows nothing, so it is tried here first."""

from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from finsight.evals.leakage import Seen
from finsight.sec.edgar import EdgarError, FilingHistory, FilingRef

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "build_breakdown.py"
SEGMENTS = "ABCDE"


def load() -> Any:
    spec = importlib.util.spec_from_file_location("build_breakdown", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load()


def report(number: int) -> str:
    """A report with five tagged segments and a discussion with one plain table."""
    period = "<startDate>2025-07-01</startDate><endDate>2026-06-30</endDate>"
    contexts, figures = "", ""
    for i, name in enumerate(SEGMENTS):
        contexts += (
            f'<xbrli:context id="{name}"><xbrli:entity><xbrli:segment><xbrldi:explicitMember '
            f'dimension="us-gaap:StatementBusinessSegmentsAxis">x:{name}Member'
            f"</xbrldi:explicitMember></xbrli:segment></xbrli:entity><xbrli:period>"
            f"{period.replace('<', '<xbrli:').replace('<xbrli:/', '</xbrli:')}"
            "</xbrli:period></xbrli:context>"
        )
        figures += (
            f'<ix:nonFraction name="us-gaap:Revenues" contextRef="{name}" unitRef="usd" '
            f'scale="6">{number + 1},{101 + 37 * i}</ix:nonFraction> '
        )
    unit = '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
    return (
        f"<html><div>{contexts}{unit}</div><p>Item 7. Management's Discussion</p><table>"
        "<tr><td></td><td>2026</td><td>2025</td></tr>"
        f"<tr><td>Tons of steel shipped</td><td>{number + 11}</td><td>9</td></tr>"
        f"<tr><td>Average train speed</td><td>{number + 13}</td><td>8</td></tr></table>"
        f"<p>Item 8. Statements</p><p>{figures}</p></html>"
    )


class FakeEdgar:
    """Companies C0, C1, ...: some already used, some too young, one with a broken report."""

    def __init__(self, contact: str) -> None:
        self.companies = [(f"C{i}", 100 + i, f"Secretco{i} Inc") for i in range(60)]

    def lookup(self, ticker: str) -> tuple[int, str]:
        for known, cik, name in self.companies:
            if known == ticker:
                return cik, name
        raise EdgarError(ticker)

    def largest(self, count: int) -> list[tuple[str, int, str]]:
        return self.companies[:count]

    def history(self, cik: int) -> FilingHistory:
        return FilingHistory(
            ("Oldname Corp",) if cik == 101 else (),
            latest="2026-03-01" if cik == 102 else "2026-08-20",
            first="2023-02-01" if cik == 103 else "2004-02-01",
        )

    def find_10k(self, ticker: str) -> FilingRef:
        cik, name = self.lookup(ticker)
        return FilingRef(ticker, name, cik, f"0001-26-{cik}", "a.htm", "2026-06-30", 2026)

    def fetch_html(self, ref: FilingRef) -> str:
        if ref.ticker == "C4":
            raise EdgarError(f"{ref.company} could not be read")
        return report(ref.cik)

    def fetch_labels(self, ref: FilingRef | None) -> dict[str, Any]:
        words = {
            f"x_{n}Member": {"lang": {"en-us": {"role": {"label": f"Unit {n}lpha"}}}}
            for n in SEGMENTS
        }
        return {"instance": {"a.htm": {"tag": words}}}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    library = tmp_path / "library" / "index" / "chunks.jsonl"
    library.parent.mkdir(parents=True)
    library.write_text(json.dumps({"ticker": "C0"}) + "\n", "utf-8")
    # C5 is in the training data; C1 was called Oldname Corp there; C6's figure stands in it.
    seen = Seen({"C5"}, names={"oldname"}, texts=["Secretco6: revenue 107,101 in all"])
    monkeypatch.setattr(script, "EdgarClient", FakeEdgar)
    monkeypatch.setattr(script, "DATA_DIR", tmp_path)
    monkeypatch.setattr(script, "SEALED", tmp_path / "eval" / "final.zip")
    monkeypatch.setattr(script, "RECORD", tmp_path / "final-test.json")
    monkeypatch.setattr(script, "MIN_QUESTIONS", 280)
    monkeypatch.setattr(script, "training_data", lambda: seen)
    return tmp_path


def test_the_final_test_is_sealed_without_showing_a_company(
    fake: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    script.build_final()
    shown = capsys.readouterr().out + (fake / "final-test.json").read_text("utf-8")
    assert "Secretco" not in shown and "steel" not in shown.lower()
    record = json.loads((fake / "final-test.json").read_text("utf-8"))
    with zipfile.ZipFile(fake / "eval" / "final.zip") as sealed:
        rows = [json.loads(line) for line in sealed.read("questions.jsonl").splitlines()]
        filings = json.loads(sealed.read("filings.json"))
        assert len(sealed.read("random-number.txt")) == 32
    assert record["questions"] == len(rows) >= 280
    assert record["companies"] == len(filings) >= 40
    # used, renamed, no new report, too young, broken, trained on, figure in the training data
    assert not {f["ticker"] for f in filings} & {f"C{i}" for i in range(7)}


def test_the_final_test_is_never_made_twice(fake: Path) -> None:
    script.build_final()
    before = (fake / "eval" / "final.zip").read_bytes()
    with pytest.raises(SystemExit, match="exists already"):
        script.build_final()
    assert (fake / "eval" / "final.zip").read_bytes() == before


def test_it_stops_when_the_sec_does_not_answer(
    fake: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(self: FakeEdgar, ref: FilingRef) -> str:
        raise EdgarError(f"{ref.company} could not be read")

    monkeypatch.setattr(FakeEdgar, "fetch_html", refuse)
    with pytest.raises(SystemExit, match="Too many errors"):
        script.build_final()
    shown = capsys.readouterr().out
    assert "EdgarError" in shown and "Secretco" not in shown
    assert not (fake / "eval" / "final.zip").exists()


def test_an_overlap_stops_the_development_set_too() -> None:
    questions = script.questions_of(
        "C7", "Secretco7 Inc", 2026, report(7), FakeEdgar("").fetch_labels(None),
        "development", "42",
    )  # fmt: skip
    with pytest.raises(SystemExit, match="overlaps"):
        script.stop_if_seen(questions, [], Seen(tickers={"C7"}))
