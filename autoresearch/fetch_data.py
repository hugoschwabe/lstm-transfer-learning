"""
Fetch and cache the market data required to run the strategy.

The raw 1-minute bars are downloaded from Alpaca (or Tiingo) using YOUR OWN API
keys from `.env` and cached under `data/`. They are intentionally NOT committed
to this repository: redistributing provider market data is restricted by their
terms of service, so every user downloads it once with their own credentials.

Usage:
    python -m autoresearch.fetch_data
"""

from autoresearch import data as data_mod

# Universe mirrors strategy.run_pipeline(): the leveraged source ETF, a macro
# context ticker, and the SOXL (ICE Semiconductor Index) constituent list.
SOURCE_ETF = "SOXL"
MACRO_CONTEXT = "QQQ"
SOXL_HOLDINGS = [
    "NVDA", "AVGO", "AMD", "QCOM", "TXN", "AMAT", "MU", "INTC", "LRCX", "ADI",
    "KLAC", "NXPI", "MRVL", "ARM", "ON", "MCHP", "MPWR", "SWKS", "QRVO", "STM",
    "TER", "WDC", "ENTG", "LSCC", "POWI", "RMBS", "ALGM", "CRUS", "SLAB", "SYNA",
]

API = "alpaca"          # or "tiingo"
START_DATE = "2024-04-26"
END_DATE = "2026-04-26"


def main() -> None:
    universe = [SOURCE_ETF, MACRO_CONTEXT, *SOXL_HOLDINGS]
    for ticker in universe:
        print(f"Fetching {ticker} ...")
        data_mod.get_data(ticker, START_DATE, END_DATE, API)
    print("\nDone. Data cached under data/ — you can now run `python -m autoresearch.strategy`.")


if __name__ == "__main__":
    main()
