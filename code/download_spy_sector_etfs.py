#!/usr/bin/env python3
"""
Download daily prices for SPY and the nine original Select Sector SPDR ETFs,
from the start of each fund's history through 31 December 2026.

    SPY  SPDR S&P 500 ETF (trading since January 1993)
    XLB  Materials        XLE  Energy          XLF  Financials
    XLI  Industrials      XLK  Technology      XLP  Consumer Staples
    XLV  Health Care      XLU  Utilities       XLY  Consumer Discretionary
    (the sector funds have traded since December 1998)

Outputs, in the output folder (default data/etf_data in the repository):
    raw/<TICKER>.csv          Open, High, Low, Close, Adj Close, Volume, full history
    adj_close.csv             adjusted closes, one column per ticker, common dates only
    log_returns.csv           daily log returns of adjusted closes, common dates only
    volume.csv                daily share volume, common dates only
    summary.csv               first and last date, number of days, gaps, per ticker

"Adj Close" includes dividends and splits, so log returns of it are total returns.
The common-dates panels start on the first day on which all ten funds traded.

Requirements:  pip install yfinance pandas numpy
Usage:         python code/download_spy_sector_etfs.py [--out data/etf_data] [--end 2026-12-31]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    sys.exit("yfinance is not installed: run  pip install yfinance pandas numpy")

TICKERS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]


def download_one(ticker: str, start: str, end_exclusive: str, retries: int = 3) -> pd.DataFrame:
    """Daily bars for one ticker, unadjusted OHLC plus Adj Close, with retries."""
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            df = yf.download(
                ticker,
                start=start,
                end=end_exclusive,      # yfinance treats 'end' as exclusive
                interval="1d",
                auto_adjust=False,      # keep both Close and Adj Close
                actions=False,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                raise RuntimeError("no rows returned")
            # Newer yfinance versions return (field, ticker) column pairs even for one ticker.
            if isinstance(df.columns, pd.MultiIndex):
                df = df.xs(ticker, axis=1, level=-1) if ticker in df.columns.get_level_values(-1) \
                    else df.droplevel(-1, axis=1)
            missing = [c for c in COLUMNS if c not in df.columns]
            if missing:
                raise RuntimeError(f"missing columns {missing}")
            df = df[COLUMNS].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.index.name = "Date"
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df
        except Exception as e:  # network hiccups, rate limits
            last_error = e
            wait = 5 * attempt
            print(f"  {ticker}: attempt {attempt} failed ({e}); retrying in {wait} s")
            time.sleep(wait)
    raise RuntimeError(f"{ticker}: download failed after {retries} attempts: {last_error}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "data" / "etf_data"),
                    help="output folder (default: data/etf_data in the repository)")
    ap.add_argument("--start", default="1993-01-01", help="earliest date to request (default: 1993-01-01)")
    ap.add_argument("--end", default="2026-12-31", help="last date to keep, inclusive (default: 2026-12-31)")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    end_inclusive = pd.Timestamp(args.end)
    end_exclusive = (end_inclusive + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    frames, rows = {}, []
    for t in TICKERS:
        print(f"Downloading {t} ...")
        df = download_one(t, args.start, end_exclusive)
        df = df.loc[:end_inclusive]
        df.to_csv(out / "raw" / f"{t}.csv", float_format="%.6f")
        frames[t] = df
        bad = int((df["Adj Close"] <= 0).sum() + df["Adj Close"].isna().sum())
        rows.append({"ticker": t, "first_date": df.index[0].date(), "last_date": df.index[-1].date(),
                     "n_days": len(df), "bad_or_missing_adj_close": bad})
        print(f"  {t}: {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}")
        time.sleep(1)  # be gentle with the data source

    # Aligned panels on dates when every fund traded.
    adj = pd.DataFrame({t: f["Adj Close"] for t, f in frames.items()})[TICKERS]
    vol = pd.DataFrame({t: f["Volume"] for t, f in frames.items()})[TICKERS]
    common_start = max(f.index[0] for f in frames.values())
    adj = adj.loc[common_start:]
    vol = vol.loc[common_start:]

    # Days on which some fund is missing after the common start (should be none).
    gaps = adj.isna().sum()
    for r in rows:
        r["missing_days_in_common_panel"] = int(gaps[r["ticker"]])
    adj = adj.dropna(how="any")
    vol = vol.reindex(adj.index)

    logret = np.log(adj).diff().dropna(how="all")

    adj.to_csv(out / "adj_close.csv", float_format="%.6f")
    vol.to_csv(out / "volume.csv", float_format="%.0f")
    logret.to_csv(out / "log_returns.csv", float_format="%.8f")
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)

    print("\nSummary")
    print(summary.to_string(index=False))
    print(f"\nCommon panel: {adj.index[0].date()} to {adj.index[-1].date()}, "
          f"{len(adj)} days of prices, {len(logret)} days of returns.")
    largest = logret.abs().stack().nlargest(5)
    print("Largest absolute daily log returns (check against known events):")
    for (d, t), v in largest.items():
        print(f"  {d.date()}  {t}  {logret.loc[d, t]:+.4f}")
    print(f"\nFiles written to {out.resolve()}")


if __name__ == "__main__":
    main()
