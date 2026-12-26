"""Plain-English summaries of a simulation, for readers without a finance background."""
from __future__ import annotations

import pandas as pd

from .simulator import PairsConfig

REASONS = {
    "target": "the gap closed, as hoped",
    "stop loss": "the gap kept growing and hit the stop loss",
    "time limit": "it reached the maximum holding time",
    "year end": "the year ended",
    "end of backtest": "the backtest ended while it was still open (unfinished)",
}


def money(v: float) -> str:
    return f"{'-' if round(v) < 0 else ''}${abs(v):,.0f}"


def verdict(x: str, y: str, cfg: PairsConfig, years: pd.DataFrame,
            trades: pd.DataFrame, metrics: pd.Series) -> tuple[str, str]:
    """Return ``(headline, detail)``."""
    n_years = len(years)
    if trades.empty:
        if (years["status"] == "Not enough history").all():
            return ("Not enough price history",
                    f"{x} and {y} don't share the {cfg.form_years} year(s) of earlier prices needed "
                    "to learn from. Try later trading years or a shorter learning period.")
        if not years["can_trade"].any():
            return ("The strategy stayed out of the market",
                    f"In all {n_years} years, {x} and {y} failed the checks for a dependable link, "
                    "so no money was put at risk. This is common: most pairs don't pass.")
        return ("The pair qualified, but no trade opened",
                f"The gap between {x} and {y} never gave a usable signal at an entry level of "
                f"{cfg.entry:g}. A lower entry level would trade more often.")

    total, n = metrics["total_return_%"], len(trades)
    wins = int((trades["net_pnl"] > 0).sum())
    pnl = trades["net_pnl"].sum()
    span = f"{n_years} year{'s' if n_years > 1 else ''}"
    headline = (f"{'Made' if pnl >= 0 else 'Lost'} {money(abs(pnl))} "
                f"({total:+.1f}%) over {span}")
    detail = f"{n} trade{'s' if n > 1 else ''}, {wins} of them profitable. "
    if abs(metrics["sharpe"]) < 2 * metrics["sharpe_se"]:
        detail += "That isn't enough evidence to rule out luck, good or bad."
    else:
        detail += ("That is unlikely to be luck alone, but choosing the pair or the settings "
                   "with hindsight can also produce a result like this.")
    return headline, detail


def describe_trade(trade: pd.Series, x: str, y: str) -> str:
    """Tell the story of one row of the ``trades`` table."""
    long_x = trade["side"] == "long spread"
    buy, short = (x, y) if long_x else (y, x)
    buy_v, short_v = ((trade["value_x"], trade["value_y"]) if long_x
                      else (trade["value_y"], trade["value_x"]))
    return (f"{x} looked unusually {'cheap' if long_x else 'expensive'} compared with {y} "
            f"(z = {trade['z_signal']:.2f}). On {trade['entry']:%d %b %Y} the strategy bought "
            f"{money(buy_v)} of {buy} and shorted {money(abs(short_v))} of {short}. "
            f"It closed on {trade['exit']:%d %b %Y}, after {trade['days']} trading days, because "
            f"{REASONS[trade['reason']]}. Result after costs: {money(trade['net_pnl'])}. "
            f"At its worst, it was at {money(trade['worst_pnl'])}.")
