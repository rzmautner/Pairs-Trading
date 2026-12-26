"""Price download helpers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_log_prices(tickers, start="2015-01-01", end="2025-01-01",
                    drop_missing=True) -> pd.DataFrame:
    """Download adjusted closes from Yahoo Finance and return log prices.

    Columns with any missing values are dropped (and reported) when
    ``drop_missing`` is True, as in ``exploration/pairs-screening.ipynb``.
    """
    import yfinance as yf  # imported lazily so tests don't need network/yfinance

    tickers = list(tickers)
    px = yf.download(tickers, start=start, end=end, auto_adjust=True,
                     progress=False)["Close"]
    if px.empty or px.dropna(how="all").empty:
        raise RuntimeError(f"No price data downloaded for {tickers} "
                           "(check your internet connection / ticker symbols).")
    if isinstance(px, pd.Series):
        px = px.to_frame(tickers[0])
    if drop_missing:
        missing = px.columns[px.isna().any()]
        if len(missing):
            print("Dropping (missing data):", list(missing))
        px = px.drop(columns=missing)
        px = px[[t for t in tickers if t in px.columns]]
    return np.log(px).dropna()


def load_universe() -> pd.DataFrame:
    """S&P 500 members (late 2026) with columns ``name`` and ``sector``, indexed by ticker.

    A list of today's members leaves out companies that failed or were removed,
    so backtests on it look better than they would have in real time.
    """
    return pd.read_csv(Path(__file__).with_name("universe.csv"), index_col="ticker",
                       keep_default_na=False)
