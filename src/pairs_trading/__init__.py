"""Pairs-trading research toolkit.

Reusable versions of the code developed in the notebooks under
``exploration/`` and ``backtesting/``.
"""
from .data import load_log_prices
from .coint import eg_test, half_life, screen_pairs
from .backtest import backtest_window, walk_forward

__all__ = [
    "load_log_prices",
    "eg_test",
    "half_life",
    "screen_pairs",
    "backtest_window",
    "walk_forward",
]
