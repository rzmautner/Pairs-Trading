"""Continuous pairs-trading simulator for any two stocks.

Same strategy as :func:`pairs_trading.backtest.walk_forward`, but the whole
backtest runs as one simulation, so a trade can stay open across year-end.

No look-ahead: beta, mu and sigma for a trading year are estimated only on the
``form_years`` calendar years before it, and a signal seen at one close is
executed at the next close.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

YEAR_END_MODES = ("keep", "update", "close")

TRADE_COLUMNS = ["entry", "exit", "side", "days", "net_pnl", "return_%", "reason",
                 "z_signal", "z_exit", "worst_pnl", "beta", "value_x", "value_y"]


@dataclass(frozen=True)
class PairsConfig:
    """Every setting of the strategy.

    ``year_end`` decides what happens to a trade that is open on 31 December:
    ``"keep"`` holds it with the beta, mu and sigma it was opened with,
    ``"update"`` holds it but measures z with the new year's values (share
    counts do not change), and ``"close"`` closes it, like ``walk_forward``.
    """
    form_years: int = 3
    start_year: int = 2018
    end_year: int = 2024
    entry: float = 2.0
    z_exit: float = 0.0
    stop: float | None = 4.0
    year_end: str = "keep"
    max_days: int | None = None
    require_test: bool = True
    p_max: float = 0.05
    capital: float = 100_000
    borrow_fee: float = 0.003
    tc_bps: float = 5.0

    def __post_init__(self):
        if self.form_years < 1:
            raise ValueError("The formation period must be at least 1 year.")
        if self.end_year < self.start_year:
            raise ValueError("The last trading year must not be before the first.")
        if not 0 <= self.z_exit < self.entry:
            raise ValueError("The exit level must be at least 0 and below the entry level.")
        if self.stop is not None and self.stop <= self.entry:
            raise ValueError("The stop loss must be above the entry level.")
        if self.year_end not in YEAR_END_MODES:
            raise ValueError(f"year_end must be one of {YEAR_END_MODES}.")
        if self.max_days is not None and self.max_days < 1:
            raise ValueError("The maximum holding time must be at least 1 day.")
        if self.capital <= 0:
            raise ValueError("Capital must be positive.")


def fit_year(logp: pd.DataFrame, x: str, y: str, year: int, cfg: PairsConfig) -> dict:
    """Estimate one trading year's parameters from the years before it."""
    start, end = pd.Timestamp(year - cfg.form_years, 1, 1), pd.Timestamp(year, 1, 1)
    form = logp.loc[(logp.index >= start) & (logp.index < end), [x, y]]
    out = {"year": year, "p_value": np.nan, "beta": np.nan, "mu": np.nan, "sigma": np.nan}
    # Prices must start within the first days of the window, or the stock is too young
    if form.empty or form.index[0] > start + pd.Timedelta(days=10):
        return {**out, "status": "Not enough history", "can_trade": False}

    ols = sm.OLS(form[x], sm.add_constant(form[y])).fit()
    out.update(p_value=float(coint(form[x], form[y])[1]), mu=float(ols.params.iloc[0]),
               beta=float(ols.params.iloc[1]), sigma=float(ols.resid.std(ddof=1)))
    if out["beta"] <= 0:                    # both legs would point the same way: not a hedge
        return {**out, "status": "No usable hedge", "can_trade": False}
    passed = out["p_value"] < cfg.p_max
    return {**out, "status": "Passed" if passed else "Failed test",
            "can_trade": passed or not cfg.require_test}


def simulate(logp: pd.DataFrame, x: str, y: str, cfg: PairsConfig = PairsConfig()):
    """Backtest ``x`` against ``y``. Returns ``(years, daily, trades)``.

    ``years``: one row per trading year with the fitted parameters and status.
    ``daily``: z, position (+1 long x / short y, -1 the opposite), costs and net
    P&L, in the format :func:`performance_metrics` expects. ``scale`` is the year
    whose parameters z was measured with.
    ``trades``: one row per round trip, with the reason it closed.
    """
    if x == y:
        raise ValueError("Choose two different stocks.")
    years = pd.DataFrame([fit_year(logp, x, y, yr, cfg)
                          for yr in range(cfg.start_year, cfg.end_year + 1)]).set_index("year")
    par = years.to_dict("index")

    data = logp.loc[(logp.index >= pd.Timestamp(cfg.start_year, 1, 1))
                    & (logp.index < pd.Timestamp(cfg.end_year + 1, 1, 1)), [x, y]]
    if data.empty:
        raise ValueError("There are no prices in the trading period.")
    dates, L = data.index, data.to_numpy()
    P = np.exp(L)

    def zscore(i, yr):
        return (L[i, 0] - par[yr]["beta"] * L[i, 1] - par[yr]["mu"]) / par[yr]["sigma"]

    shares = np.zeros(2)
    state = target = 0
    wait, reason, scale, signal_z, trade = False, "", dates[0].year, np.nan, None
    rows, trades = [], []

    for i, t in enumerate(dates):
        last = i == len(dates) - 1
        year_ends = last or dates[i + 1].year != t.year
        gross = borrow = tc = 0.0

        # (a) P&L from yesterday's holdings
        if i > 0:
            gross = float(shares @ (P[i] - P[i - 1]))
            short_value = float(-(np.minimum(shares, 0) @ P[i - 1]))
            borrow = cfg.borrow_fee / 360 * short_value * (t - dates[i - 1]).days

        # Which year's parameters measure an open trade today?
        if state != 0 and cfg.year_end == "update" and par[t.year]["beta"] > 0:
            scale = t.year

        # (b) Execute yesterday's decision at today's close
        if last or (year_ends and cfg.year_end == "close"):
            if target != 0:
                reason = "end of backtest" if last else "year end"
            target = 0
        opened = closed = False
        if target != state:
            if target != 0:
                scale, opened = t.year, True
                beta = par[scale]["beta"]
                D = cfg.capital / (1 + beta)               # gross exposure = capital
                new = target * np.array([D / P[i, 0], -beta * D / P[i, 1]])
                trade = {"entry": t, "side": "long spread" if target > 0 else "short spread",
                         "days": 0, "net_pnl": 0.0, "worst_pnl": 0.0, "z_signal": signal_z,
                         "beta": beta, "value_x": new[0] * P[i, 0], "value_y": new[1] * P[i, 1]}
            else:
                new, closed = np.zeros(2), True
            tc = cfg.tc_bps / 1e4 * float(np.abs(new - shares) @ P[i])
            shares, state = new, target

        net = gross - borrow - tc
        if trade is not None:
            trade["days"] += not opened
            trade["net_pnl"] += net
            trade["worst_pnl"] = min(trade["worst_pnl"], trade["net_pnl"])
            if closed:
                trades.append({**trade, "exit": t, "reason": reason, "z_exit": zscore(i, scale),
                               "return_%": 100 * trade["net_pnl"] / cfg.capital})
                trade = None

        # (c) Decide tomorrow's position from today's z
        if state == 0:
            scale = t.year
        z = zscore(i, scale)
        if year_ends and cfg.year_end == "close":
            wait = False
        if wait and abs(z) < cfg.entry:        # after a stop, wait for z to come back inside ±entry
            wait = False
        if state == 0:
            # No new trade on a year's last day: it would open on parameters already out of date.
            # No new trade beyond the stop either: it would be stopped out at once.
            inside = cfg.stop is None or abs(z) < cfg.stop
            if par[t.year]["can_trade"] and not wait and not year_ends and inside \
                    and abs(z) > cfg.entry:
                target, signal_z = (-1 if z > 0 else 1), z
        else:
            gap = z * -state                   # > 0 while the spread is still stretched
            if gap <= cfg.z_exit:
                target, reason = 0, "target"
            elif cfg.stop is not None and gap > cfg.stop:
                target, reason, wait = 0, "stop loss", True
            elif cfg.max_days is not None and trade["days"] >= cfg.max_days - 1:
                target, reason, wait = 0, "time limit", True

        rows.append((t, z, scale, state, gross, borrow, tc, net))

    daily = pd.DataFrame(rows, columns=["date", "z", "scale", "position", "gross",
                                        "borrow", "tc", "net"]).set_index("date")
    return years, daily, pd.DataFrame(trades, columns=TRADE_COLUMNS)
