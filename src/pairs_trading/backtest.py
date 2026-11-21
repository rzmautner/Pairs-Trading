"""Walk-forward pairs-trading backtest (from backtesting/hd-shw.ipynb).

Formation window: Engle-Granger test + OLS hedge regression, then beta, mu and
sigma are frozen. Trading window: trade the z-score of the spread
x - beta*y - mu using those frozen parameters, so there is no look-ahead bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def backtest_window(logp, x, y, form_start, trade_start, trade_end,
                    entry=2.0, z_exit=0.0, stop=None,
                    capital=100_000, borrow_fee=0.003, tc_bps=5.0, p_max=0.05):
    """Fit on [form_start, trade_start), trade on [trade_start, trade_end).

    Signals use day t's close; trades execute at day t+1's close. Positions are
    force-closed on the last day of the trading window. If the formation
    p-value is >= ``p_max``, no positions are opened.

    Returns ``(info, daily)``: a dict of window parameters and P&L totals, and
    a DataFrame of daily z, position, gross, borrow, tc and net P&L.
    """
    # ---- 1. Split into formation and trading windows (half-open) ----
    idx = logp.index
    form = logp.loc[(idx >= form_start) & (idx < trade_start)]
    trade = logp.loc[(idx >= trade_start) & (idx < trade_end)]

    # ---- 2. Formation: test, then freeze beta, mu, sigma ----
    _, pval, _ = coint(form[x], form[y])
    ols = sm.OLS(form[x], sm.add_constant(form[y])).fit()
    mu, beta = ols.params.iloc[0], ols.params.iloc[1]
    sigma = ols.resid.std(ddof=1)
    info = dict(form_start=form_start, trade_start=trade_start, trade_end=trade_end,
                p_value=pval, beta=beta, mu=mu, sigma=sigma, traded=bool(pval < p_max))

    # ---- 3. Trading window: z-score with the FROZEN parameters ----
    z = (trade[x] - beta * trade[y] - mu) / sigma
    px = np.exp(trade)                       # back to dollar prices for P&L
    dates = trade.index

    n = {x: 0.0, y: 0.0}                     # shares held (negative = short)
    state, target, wait, n_trades = 0, 0, False, 0
    rows = []
    for i, t in enumerate(dates):
        P = px.loc[t]
        gross = borrow = tc = 0.0

        # (a) P&L from yesterday's holdings
        if i > 0:
            prev = dates[i - 1]
            dP = P - px.loc[prev]
            gross = n[x] * dP[x] + n[y] * dP[y]
            short_val = sum(-n[c] * px.loc[prev, c] for c in (x, y) if n[c] < 0)
            borrow = borrow_fee / 360 * short_val * (t - prev).days

        # (b) Execute yesterday's decision at today's close; force-close on last day
        if i == len(dates) - 1:
            target = 0
        if target != state:
            D = capital / (1 + beta)                       # gross exposure = capital
            new = {x: target * D / P[x],
                   y: -target * beta * D / P[y]}
            tc = tc_bps / 1e4 * sum(abs(new[c] - n[c]) * P[c] for c in (x, y))
            if state == 0:
                n_trades += 1
            n, state = new, target

        # (c) Decide tomorrow's position from today's z
        zt = z.loc[t]
        if wait and abs(zt) < entry:          # after a stop, wait for z to come back inside ±entry
            wait = False
        if state == 0 and info["traded"] and not wait:
            if zt > entry:
                target = -1                   # spread rich: short x, long y
            elif zt < -entry:
                target = +1                   # spread cheap: long x, short y
        elif state == +1:
            if zt >= -z_exit:
                target = 0
            elif stop is not None and zt < -stop:
                target, wait = 0, True
        elif state == -1:
            if zt <= z_exit:
                target = 0
            elif stop is not None and zt > stop:
                target, wait = 0, True

        rows.append(dict(date=t, z=zt, position=state, gross=gross,
                         borrow=borrow, tc=tc, net=gross - borrow - tc))

    daily = pd.DataFrame(rows).set_index("date")
    info.update(n_trades=n_trades, gross_pnl=daily["gross"].sum(),
                borrow=daily["borrow"].sum(), tc=daily["tc"].sum(),
                net_pnl=daily["net"].sum())
    return info, daily


def walk_forward(logp, x, y, form_years, trade_years, **kw):
    """Run backtest_window once per calendar trading year.

    Returns ``(summary, daily)``: one summary row per year (indexed by year,
    with a ``return_%`` column) and the concatenated daily frame.
    """
    infos, dailies = [], []
    for yr in trade_years:
        info, daily = backtest_window(logp, x, y,
                                      form_start=f"{yr - form_years}-01-01",
                                      trade_start=f"{yr}-01-01",
                                      trade_end=f"{yr + 1}-01-01", **kw)
        info["year"] = yr
        infos.append(info)
        dailies.append(daily.assign(year=yr))
    summary = pd.DataFrame(infos).set_index("year")
    summary["return_%"] = 100 * summary["net_pnl"] / kw.get("capital", 100_000)
    return summary, pd.concat(dailies)
