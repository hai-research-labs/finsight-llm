"""Downloading the reports of a list of companies for training or testing."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from finsight.data import corpus
from finsight.rag.index import HybridIndex
from finsight.sec.edgar import EdgarClient
from tests.helpers import HashEmbedder
from tests.integration.sec_site import SecSite


def test_reports_are_kept_with_their_figures_and_an_unknown_company_is_skipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(corpus, "FastEmbedder", HashEmbedder)
    client = EdgarClient(
        "tests tests@example.com",
        client=httpx.Client(
            transport=httpx.MockTransport(SecSite()),
            headers={"User-Agent": "tests tests@example.com"},
        ),
    )
    corpus.download_corpus(client, ["AAPL", "ZZZZ", "TSLA"], max_words=300, work_dir=tmp_path)
    filings = json.loads((tmp_path / "filings.json").read_text("utf-8"))
    assert {t: f["fiscal_year"] for t, f in filings.items()} == {"AAPL": 2023, "TSLA": 2024}
    assert "skip ZZZZ" in capsys.readouterr().out
    assert corpus.load_facts(tmp_path, "TSLA")["cik"] == 1318605
    index = HybridIndex.load(tmp_path / "index", HashEmbedder())
    assert {(c.ticker, c.fiscal_year) for c in index.chunks} == {("AAPL", 2023), ("TSLA", 2024)}
