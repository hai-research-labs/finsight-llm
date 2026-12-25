"""finsight.sec.edgar with mocked HTTP."""

from __future__ import annotations

import httpx
import pytest

from finsight.sec.edgar import EdgarClient, EdgarError


def edgar_handler(request: httpx.Request) -> httpx.Response:
    assert "@" in request.headers["User-Agent"]
    if request.url.path == "/files/company_tickers.json":
        return httpx.Response(
            200, json={"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"}}
        )
    if request.url.path == "/submissions/CIK0000320193.json":
        return httpx.Response(
            200,
            json={
                "filings": {
                    "recent": {
                        "form": ["8-K", "10-K", "10-K"],
                        "accessionNumber": ["x", "0000320193-23-000106", "0000320193-22-000108"],
                        "primaryDocument": ["a.htm", "aapl-20230930.htm", "aapl-20220924.htm"],
                        "reportDate": ["2023-11-02", "2023-09-30", "2022-09-24"],
                    },
                    "files": [],
                }
            },
        )
    if request.url.path.endswith("aapl-20230930.htm"):
        return httpx.Response(200, text="<p>10-K body</p>")
    if request.url.path == "/api/xbrl/companyfacts/CIK0000320193.json":
        return httpx.Response(200, json={"cik": 320193, "facts": {"us-gaap": {}}})
    return httpx.Response(404)


def test_edgar_finds_and_fetches_10k() -> None:
    http = httpx.Client(transport=httpx.MockTransport(edgar_handler), base_url="https://sec.gov")
    client = EdgarClient("Test test@example.com", client=http, min_interval_s=0)
    ref = client.find_10k("aapl")
    assert (ref.fiscal_year, ref.accession) == (2023, "0000320193-23-000106")
    assert ref.url.endswith("/320193/000032019323000106/aapl-20230930.htm")
    assert "10-K body" in client.fetch_html(ref)
    assert client.company_facts(ref.cik)["cik"] == 320193
    assert client.find_10k("AAPL", 2022).primary_document == "aapl-20220924.htm"
    with pytest.raises(EdgarError):
        client.find_10k("AAPL", 2010)
    with pytest.raises(EdgarError, match="Unknown ticker"):
        client.lookup("ZZZZ")


def test_edgar_requires_contact_user_agent() -> None:
    with pytest.raises(EdgarError):
        EdgarClient("")
