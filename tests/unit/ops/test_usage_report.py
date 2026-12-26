"""The operator's cost report: what the meter counted, per kind of request."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest

from finsight.ops import usage_report
from finsight.ops.identity import Tenant
from finsight.ops.storage import RequestRow, Store

NEW = RequestRow(
    channel="web", action="question", outcome="answered", source="new", total_ms=21_000,
    release="dev", small_model="m", small_model_ms=20_000, small_prompt_tokens=2_000,
    small_output_tokens=100,
)  # fmt: skip


def report(monkeypatch: pytest.MonkeyPatch, *args: str) -> None:
    monkeypatch.setattr(sys, "argv", ["usage_report", *args])
    usage_report.main()


def test_cost_per_request_and_in_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = Store(tmp_path / "finsight.db")
    store.add_request(Tenant("a", "a"), NEW)
    store.add_request(
        Tenant("b", "b"),
        dataclasses.replace(NEW, small_model_ms=10_000, small_prompt_tokens=1_000),
    )
    free = dataclasses.replace(
        NEW, source="stored", small_model_ms=0, small_prompt_tokens=0, small_output_tokens=0
    )
    store.add_request(Tenant("a", "a"), free)
    store.close()
    report(monkeypatch, "--db", str(tmp_path / "finsight.db"))
    lines = capsys.readouterr().out.splitlines()
    rows = {(w[0], w[2]): w[3:] for w in (line.split() for line in lines[1:-1])}
    # requests, visitors, model seconds, seconds each, tokens in and out each
    assert rows["web", "new"] == ["2", "2", "30.0", "15.0", "1500", "100"]
    assert rows["web", "stored"] == ["1", "1", "0.0", "0.0", "0", "0"]
    assert lines[-1] == "total: 3 requests, 30.0 model seconds"


def test_a_request_cut_off_by_a_restart_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    store = Store(tmp_path / "finsight.db")
    store.add_request(Tenant("a", "a"), dataclasses.replace(NEW, outcome="interrupted"))
    store.close()
    report(monkeypatch, "--db", str(tmp_path / "finsight.db"))
    assert "cost not known for 1 request" in capsys.readouterr().out


def test_an_empty_or_missing_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    Store(tmp_path / "finsight.db").close()
    report(monkeypatch, "--db", str(tmp_path / "finsight.db"))
    assert "total: 0 requests, 0.0 model seconds" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="No database"):
        report(monkeypatch, "--db", str(tmp_path / "other.db"))
    assert not (tmp_path / "other.db").exists()  # a wrong path creates nothing
