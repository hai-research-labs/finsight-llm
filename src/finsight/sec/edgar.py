"""Minimal SEC EDGAR client: ticker -> CIK -> 10-K filing -> HTML.

SEC rules: identify yourself in the User-Agent and stay under 10 requests/second.
https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from finsight.sec.fiscal import fiscal_year_of, named_after_start, two_names

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
EXTRA_URL = "https://data.sec.gov/submissions/{name}"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"


@dataclass(frozen=True)
class FilingRef:
    ticker: str
    company: str
    cik: int
    accession: str  # "0000320193-23-000106"
    primary_document: str
    report_date: str  # period of report, "2023-09-30"
    fiscal_year: int
    filed: str = ""  # date, "2023-11-03"

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik, accession=self.accession.replace("-", ""), document=self.primary_document
        )


@dataclass(frozen=True)
class FilingHistory:
    """What the SEC lists under one number: earlier names, and when 10-Ks were filed."""

    former_names: tuple[str, ...]
    latest: str  # filing date of the newest 10-K, "2026-10-30"; empty without one
    first: str  # of the oldest one


class EdgarError(RuntimeError):
    pass


class EdgarClient:
    def __init__(
        self, user_agent: str, client: httpx.Client | None = None, min_interval_s: float = 0.15
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise EdgarError(
                "SEC requires a User-Agent with a contact email (SEC_EDGAR_USER_AGENT)"
            )
        self._http = client or httpx.Client(timeout=30.0, follow_redirects=True)
        self._headers = {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"}
        self._min_interval_s = min_interval_s
        self._last = 0.0
        self._tickers: dict[str, tuple[int, str]] | None = None
        self._after_start: dict[int, bool] = {}  # by CIK

    def _get(self, url: str) -> httpx.Response:
        wait = self._min_interval_s - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        resp = self._http.get(url, headers=self._headers)
        if resp.status_code != 200:
            raise EdgarError(f"GET {url} -> HTTP {resp.status_code}")
        return resp

    def _listed(self) -> dict[str, tuple[int, str]]:
        if self._tickers is None:
            data: dict[str, dict[str, Any]] = self._get(TICKERS_URL).json()
            self._tickers = {
                str(v["ticker"]).upper(): (int(v["cik_str"]), str(v["title"]))
                for v in data.values()
            }
        return self._tickers

    def lookup(self, ticker: str) -> tuple[int, str]:
        """Ticker -> (CIK, company name)."""
        key = ticker.upper().replace(".", "-")
        listed = self._listed()
        if key not in listed:
            raise EdgarError(f"Unknown ticker: {ticker}")
        return listed[key]

    def find_10k(self, ticker: str, fiscal_year: int | None = None) -> FilingRef:
        """Latest 10-K, or the one for `fiscal_year` (finsight.sec.fiscal).
        Older filings live in extra pages listed under filings.files."""
        cik, company = self.lookup(ticker)
        submissions = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        pages = [submissions["filings"]["recent"]]
        extra = [f["name"] for f in submissions["filings"].get("files", [])]

        while pages:
            page = pages.pop(0)
            unknown = [""] * len(page["form"])
            for form, acc, doc, period, filed in zip(
                page["form"],
                page["accessionNumber"],
                page["primaryDocument"],
                page["reportDate"],
                page.get("filingDate", unknown),
                strict=False,
            ):
                if form != "10-K" or not period:
                    continue
                year = fiscal_year_of(period, two_names(period) and self._named_after_start(cik))
                if fiscal_year is None or year == fiscal_year:
                    return FilingRef(ticker.upper(), company, cik, acc, doc, period, year, filed)
            if not pages and extra and fiscal_year is not None:
                pages.append(self._get(EXTRA_URL.format(name=extra.pop(0))).json())
        raise EdgarError(f"No 10-K found for {ticker} (fiscal year {fiscal_year})")

    def _named_after_start(self, cik: int) -> bool:
        """The company's way to name its years (finsight.sec.fiscal). The list of filings
        does not hold it, so it is read from the SEC data."""
        if cik not in self._after_start:
            facts = self.company_facts(cik).get("facts", {}).get("us-gaap", {})
            self._after_start[cik] = named_after_start(facts)
        return self._after_start[cik]

    def largest(self, count: int) -> list[tuple[str, int, str]]:
        """(ticker, CIK, name) of the first companies on the SEC's list, which begins with
        the largest ones. A company with several share classes appears once."""
        seen: dict[int, tuple[str, int, str]] = {}
        for ticker, (cik, name) in self._listed().items():
            seen.setdefault(cik, (ticker, cik, name))
        return list(seen.values())[:count]

    def history(self, cik: int) -> FilingHistory:
        submissions = self._get(SUBMISSIONS_URL.format(cik=cik)).json()
        pages = [submissions["filings"]["recent"]]
        if extra := submissions["filings"].get("files"):
            oldest = min(extra, key=lambda f: str(f["filingFrom"]))
            pages.append(self._get(EXTRA_URL.format(name=oldest["name"])).json())
        filed = [
            day
            for page in pages
            for form, day in zip(page["form"], page["filingDate"], strict=False)
            if form in {"10-K", "10-K405"}
        ]
        names = tuple(str(n["name"]) for n in submissions.get("formerNames") or [])
        return FilingHistory(names, max(filed, default=""), min(filed, default=""))

    def fetch_html(self, ref: FilingRef) -> str:
        return self._get(ref.url).text

    def fetch_labels(self, ref: FilingRef) -> dict[str, Any]:
        """The company's own words for its tags (finsight.sec.inline.labels)."""
        words: dict[str, Any] = self._get(ref.url.rsplit("/", 1)[0] + "/MetaLinks.json").json()
        return words

    def company_facts(self, cik: int) -> dict[str, Any]:
        """All XBRL facts the company has reported (every 10-K/10-Q), as JSON."""
        facts: dict[str, Any] = self._get(FACTS_URL.format(cik=cik)).json()
        return facts
