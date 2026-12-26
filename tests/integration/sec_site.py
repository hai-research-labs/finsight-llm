"""A small copy of the SEC's site: three companies, their 10-Ks and their filed figures.

The app talks to it through its own EdgarClient, so addresses, headers and formats count.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

TICKERS = {
    "AAPL": (320193, "Apple Inc."),
    "TSLA": (1318605, "Tesla, Inc."),
    "BA": (12927, "BOEING CO"),
}
# Fiscal year -> USD millions.
FIGURES: dict[str, dict[str, dict[int, int]]] = {
    "AAPL": {
        "Revenues": {2021: 365_817, 2022: 394_328, 2023: 383_285},
        "NetIncomeLoss": {2021: 94_680, 2022: 99_803, 2023: 96_995},
    },
    "TSLA": {
        "Revenues": {2023: 96_773, 2024: 97_690},
        "NetIncomeLoss": {2023: 14_997, 2024: 7_091},
    },
    "BA": {
        "Revenues": {2021: 62_286, 2022: 66_608},
        "NetIncomeLoss": {2021: -4_202, 2022: -4_935},
    },
}
YEAR_END = {"AAPL": "09-30", "TSLA": "12-31", "BA": "12-31"}
FILED = {"AAPL": (2021, 2022, 2023), "TSLA": (2023, 2024), "BA": (2021, 2022)}
IPHONE = {2022: 205_489, 2023: 200_583}
SALES_TAG = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"


def accession(ticker: str, year: int) -> str:
    return f"{TICKERS[ticker][0]:010d}-{year % 100:02d}-000001"


def report(ticker: str, year: int) -> str:
    """A 10-K with the sections the search splits it by, and inline tags."""
    rows = FIGURES[ticker]["Revenues"]
    income = FIGURES[ticker]["NetIncomeLoss"]
    contexts = "".join(
        f'<xbrli:context id="p{y}"><xbrli:entity><xbrli:segment><xbrldi:explicitMember '
        f'dimension="srt:ProductOrServiceAxis">aapl:IPhoneMember</xbrldi:explicitMember>'
        f"</xbrli:segment></xbrli:entity><xbrli:period><xbrli:startDate>{y - 1}-10-01"
        f"</xbrli:startDate><xbrli:endDate>{y}-09-30</xbrli:endDate></xbrli:period></xbrli:context>"
        for y in IPHONE
    )
    tagged = "".join(
        f'<ix:nonFraction name="{SALES_TAG}" contextRef="p{y}" unitRef="usd" scale="6">'
        f"{value:,}</ix:nonFraction> "
        for y, value in IPHONE.items()
        if y <= year
    )
    unit = '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
    parts = f"<div>{contexts}{unit}</div><p>iPhone sales {tagged}</p>" if ticker == "AAPL" else ""
    return f"""<html><body>
<p>Item 1. Business</p><p>{TICKERS[ticker][1]} designs and sells products worldwide.</p>
<p>Item 7. Management's Discussion and Analysis</p>
<p>Total net sales were ${rows[year]:,} million in fiscal {year} compared to
${rows[year - 1]:,} million in fiscal {year - 1}.</p>{parts}
<p>Item 8. Financial Statements</p>
<p>Net income was ${income[year]:,} million in fiscal {year}.</p>
</body></html>"""


def facts(ticker: str) -> dict[str, Any]:
    end = YEAR_END[ticker]
    start = "10-01" if ticker == "AAPL" else "01-01"
    out: dict[str, Any] = {}
    for tag, values in FIGURES[ticker].items():
        rows = [
            {
                "val": millions * 1_000_000,
                "start": f"{year - 1 if ticker == 'AAPL' else year}-{start}",
                "end": f"{year}-{end}",
                "filed": f"{year}-12-31",
                "accn": accession(ticker, year),
                "form": "10-K",
                "fy": year,
            }
            for year, millions in values.items()
        ]
        out[tag] = {"units": {"USD": rows}}
    return {"cik": TICKERS[ticker][0], "facts": {"us-gaap": out}}


class SecSite:
    """Answers the client's requests. `down`: every request fails. `asked`: the addresses."""

    def __init__(self) -> None:
        self.down = False
        self.asked: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert "@" in request.headers["User-Agent"], "the SEC refuses a client without a contact"
        path = request.url.path
        self.asked.append(path)
        if self.down:
            return httpx.Response(503)
        if path == "/files/company_tickers.json":
            rows = {
                str(i): {"ticker": t, "cik_str": cik, "title": name}
                for i, (t, (cik, name)) in enumerate(TICKERS.items())
            }
            return httpx.Response(200, json=rows)
        for ticker, (cik, _) in TICKERS.items():
            if path == f"/api/xbrl/companyfacts/CIK{cik:010d}.json":
                return httpx.Response(200, json=facts(ticker))
            if path == f"/submissions/CIK{cik:010d}.json":
                years = sorted(FILED[ticker], reverse=True)
                recent = {
                    "form": ["10-K"] * len(years),
                    "accessionNumber": [accession(ticker, y) for y in years],
                    "primaryDocument": ["report.htm"] * len(years),
                    "reportDate": [f"{y}-{YEAR_END[ticker]}" for y in years],
                    "filingDate": [f"{y}-12-31" for y in years],
                }
                return httpx.Response(200, json={"filings": {"recent": recent, "files": []}})
            for year in FILED[ticker]:
                folder = f"/Archives/edgar/data/{cik}/{accession(ticker, year).replace('-', '')}"
                if path == f"{folder}/report.htm":
                    return httpx.Response(200, text=report(ticker, year))
                if path == f"{folder}/MetaLinks.json":
                    label = {"lang": {"en-us": {"role": {"terseLabel": "iPhone"}}}}
                    tags = {"instance": {"report.htm": {"tag": {"aapl_IPhoneMember": label}}}}
                    return httpx.Response(200, text=json.dumps(tags))
        return httpx.Response(404)

    def reports_read(self) -> int:
        return sum(path.endswith("/report.htm") for path in self.asked)
