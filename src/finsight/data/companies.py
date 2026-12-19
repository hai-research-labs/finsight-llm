"""Company name -> ticker for the FinanceBench open sample (it uses names, not tickers).

Some tickers changed after the filings: Activision (ATVI) was acquired in 2023 and
Block moved from SQ to XYZ in 2025, so EDGAR lookups for them may fail and are skipped.
"""

FINANCEBENCH_TICKERS: dict[str, str] = {
    "3M": "MMM", "AES Corporation": "AES", "AMD": "AMD", "Activision Blizzard": "ATVI",
    "Adobe": "ADBE", "Amazon": "AMZN", "Amcor": "AMCR", "American Express": "AXP",
    "American Water Works": "AWK", "Best Buy": "BBY", "Block": "XYZ", "Boeing": "BA",
    "CVS Health": "CVS", "Coca-Cola": "KO", "Corning": "GLW", "Costco": "COST",
    "Foot Locker": "FL", "General Mills": "GIS", "JPMorgan": "JPM",
    "Johnson & Johnson": "JNJ", "Kraft Heinz": "KHC", "Lockheed Martin": "LMT",
    "MGM Resorts": "MGM", "Microsoft": "MSFT", "Netflix": "NFLX", "Nike": "NKE",
    "Paypal": "PYPL", "PepsiCo": "PEP", "Pfizer": "PFE", "Ulta Beauty": "ULTA",
    "Verizon": "VZ", "Walmart": "WMT",
}  # fmt: skip
