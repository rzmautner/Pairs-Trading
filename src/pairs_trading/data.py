"""Price download helpers."""
from __future__ import annotations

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
