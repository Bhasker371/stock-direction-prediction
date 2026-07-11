"""
Fetch real daily OHLCV history for a ticker from Yahoo Finance's public
chart API (no API key required) and save it as a clean CSV.

Default: SPY (S&P 500 ETF), 2000-01-01 through 2024-12-31 -- a broad
market index rather than a single company, and ~6,300 trading days
(over 3x the 1,692-day sample used in the tutorial this project is
inspired by), directly testing that tutorial's own hypothesis that its
weak results might be a data-volume problem.
"""

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).resolve().parent.parent
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


def fetch(ticker: str, start: str, end: str) -> pd.DataFrame:
    period1 = int(dt.datetime.strptime(start, "%Y-%m-%d").timestamp())
    period2 = int(dt.datetime.strptime(end, "%Y-%m-%d").timestamp())

    resp = requests.get(
        CHART_URL.format(ticker=ticker),
        params={"period1": period1, "period2": period2, "interval": "1d"},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    resp.raise_for_status()
    result = resp.json()["chart"]["result"][0]

    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame({
        "date": pd.to_datetime(result["timestamp"], unit="s").normalize(),
        "open": quote["open"],
        "high": quote["high"],
        "low": quote["low"],
        "close": quote["close"],
        "volume": quote["volume"],
    })
    return df.dropna().reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Fetch daily OHLCV data from Yahoo Finance.")
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--start", default="2000-01-01")
    parser.add_argument("--end", default="2024-12-31")
    args = parser.parse_args()

    df = fetch(args.ticker, args.start, args.end)
    out_path = BASE / "data" / "raw" / f"{args.ticker.lower()}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df):,} trading days ({df['date'].min().date()} to "
          f"{df['date'].max().date()}) to {out_path}")


if __name__ == "__main__":
    main()
