"""Relative performance metrics for the daily frames returned by the backtests.

Position size is a fixed ``capital`` (profits are not reinvested), so daily
returns are net P&L / capital and they add up rather than compound.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def trade_log(daily: pd.DataFrame, capital: float = 100_000) -> pd.DataFrame:
    """One row per round-trip trade: entry, exit, side, days held, net P&L and return.

    A trade runs from the day its position is opened to the day it is closed,
    inclusive, so its P&L contains both sets of transaction costs.
    """
    held = daily["position"] != 0
    was_held = held.shift(1, fill_value=False)
    in_trade = held | was_held               # the closing day has position 0 but still has P&L
    trade_id = (held & ~was_held).cumsum()

    rows = []
    for _, d in daily[in_trade].groupby(trade_id[in_trade]):
        net = d["net"].sum()
        rows.append({"entry": d.index[0], "exit": d.index[-1],
                     "side": "long spread" if d["position"].iloc[0] > 0 else "short spread",
                     "days": len(d) - 1, "net_pnl": net, "return_%": 100 * net / capital})
    # Explicit dtypes, so an empty log still concatenates cleanly with non-empty ones
    return pd.DataFrame(rows, columns=["entry", "exit", "side", "days", "net_pnl", "return_%"]).astype(
        {"entry": "datetime64[ns]", "exit": "datetime64[ns]", "days": int,
         "net_pnl": float, "return_%": float})


def performance_metrics(daily: pd.DataFrame, capital: float = 100_000) -> pd.Series:
    """Percentage P&L and risk metrics from a daily frame with ``net`` and ``position``.

    Every day in ``daily`` counts, including days with no position (return 0).
    The Sharpe ratio subtracts no risk-free rate, because P&L excludes interest
    on the capital. Ratios are NaN if the strategy never traded.
    """
    r = daily["net"] / capital
    n = len(r)
    mean, sd = r.mean(), r.std(ddof=1)
    sharpe_daily = mean / sd if sd > 0 else np.nan

    equity = r.cumsum()
    drawdown = equity - equity.cummax().clip(lower=0)    # the peak starts at 0, before any trade
    trades = trade_log(daily, capital)

    return pd.Series({
        "total_return_%": 100 * r.sum(),
        "ann_return_%": 100 * TRADING_DAYS * mean,
        "ann_vol_%": 100 * np.sqrt(TRADING_DAYS) * sd,
        "sharpe": np.sqrt(TRADING_DAYS) * sharpe_daily,
        "sharpe_se": np.sqrt(TRADING_DAYS * (1 + sharpe_daily ** 2 / 2) / n),
        "max_drawdown_%": 100 * drawdown.min(),
        "time_in_market_%": 100 * (daily["position"] != 0).mean(),
        "n_trades": len(trades),
        "win_rate_%": 100 * (trades["net_pnl"] > 0).mean() if len(trades) else np.nan,
        "avg_trade_%": trades["return_%"].mean() if len(trades) else np.nan,
    })
