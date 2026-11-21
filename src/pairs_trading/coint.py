"""Cointegration tests and pair screening (Engle-Granger)."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def eg_test(x: pd.Series, y: pd.Series) -> dict:
    """Engle-Granger test of x on y, plus the hedge regression it runs internally."""
    stat, pval, crit = coint(x, y)
    ols = sm.OLS(x, sm.add_constant(y)).fit()
    return {"EG stat": stat, "p-value": pval, "5% crit": crit[1],
            "mu_hat": ols.params.iloc[0], "beta_hat": ols.params.iloc[1],
            "R2": ols.rsquared}


def half_life(x: pd.Series, y: pd.Series) -> float:
    """Half-life (in observations) of the OLS spread x - beta*y - mu, from an AR(1) fit."""
    spread = sm.OLS(x, sm.add_constant(y)).fit().resid
    ar = pd.DataFrame({"s": spread, "s_lag": spread.shift(1)}).dropna()
    phi = sm.OLS(ar["s"], ar["s_lag"]).fit().params["s_lag"]
    return float(np.log(0.5) / np.log(phi))


def screen_pairs(logp: pd.DataFrame, group_of: dict | None = None) -> pd.DataFrame:
    """Run the Engle-Granger test on every pair of columns, sorted by p-value.

    ``group_of`` optionally maps ticker -> sector, added as columns.
    Note: with N tickers you run N(N-1)/2 tests, so expect ~5% false
    positives at p < 0.05.
    """
    rows = []
    for a, b in combinations(logp.columns, 2):
        p = coint(logp[a], logp[b])[1]
        row = {"stock_a": a, "stock_b": b, "pvalue": p}
        if group_of:
            row["sector_a"], row["sector_b"] = group_of.get(a), group_of.get(b)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("pvalue").reset_index(drop=True)
