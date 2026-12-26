"""Pairs-trading research toolkit.

Reusable versions of the code developed in the notebooks under
``exploration/`` and ``backtesting/``.
"""
from .data import load_log_prices, load_universe
from .coint import eg_test, half_life, screen_pairs
from .backtest import backtest_window, walk_forward
from .metrics import performance_metrics, trade_log
from .simulator import PairsConfig, simulate
from .explain import describe_trade, verdict

__all__ = [
    "load_log_prices",
    "load_universe",
    "eg_test",
    "half_life",
    "screen_pairs",
    "backtest_window",
    "walk_forward",
    "performance_metrics",
    "trade_log",
    "PairsConfig",
    "simulate",
    "describe_trade",
    "verdict",
]
