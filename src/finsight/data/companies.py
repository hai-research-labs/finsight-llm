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

# FinanceBench names a year by the calendar year it ends in, also where the company does not:
# (ticker, year in FinanceBench) -> the company's own name for that year.
FINANCEBENCH_YEARS: dict[tuple[str, int], int] = {("ULTA", 2023): 2022}

# SFT v2/v3 training companies (none of them in FinanceBench) and the ones held out
# for its validation split. Shared by the data builders and the held-out test set.
TRAIN_TICKERS = [
    "AAPL", "NVDA", "GOOGL", "META", "TSLA", "ORCL", "CSCO", "INTC", "IBM", "QCOM",
    "TXN", "AVGO", "CRM", "HD", "LOW", "TGT", "MCD", "SBUX", "DIS", "CMCSA",
    "T", "UNH", "ABBV", "MRK", "LLY", "ABT", "TMO", "BMY", "AMGN", "GILD",
    "CAT", "DE", "HON", "GE", "UPS", "FDX", "RTX", "NOC", "GD", "XOM",
    "CVX", "COP", "PG", "CL", "MO", "PM", "MDLZ", "KMB", "HSY", "F",
    "GM", "NEE", "DUK", "SO", "TJX", "DG", "ADP", "INTU", "ISRG", "MMC",
]  # fmt: skip
VAL_TICKERS = {"QCOM", "LOW", "BMY", "DE", "COP", "HSY"}  # held out from SFT training

# Held-out test set (scripts/build_heldout.py): large US companies in neither the
# SFT data nor FinanceBench, across sectors. The builder also drops any ticker that
# appears in the v1 training data.
HELDOUT_TICKERS = [
    "AMAT", "LRCX", "MU", "ADI", "KLAC", "NOW", "PANW", "SNPS", "CDNS", "ADSK",
    "BKNG", "CMG", "ORLY", "AZO", "ROST", "YUM", "CI", "ELV", "HUM", "ZTS",
    "REGN", "VRTX", "SYK", "BSX", "MDT", "DHR", "ETN", "EMR", "ITW", "WM",
    "UNP", "CSX", "NSC", "LIN", "APD", "SHW", "ECL", "NUE", "EOG", "SLB",
    "PSX", "MPC", "KR", "SYY", "CTAS", "PAYX", "FAST",
]  # fmt: skip
