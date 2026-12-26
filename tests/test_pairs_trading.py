"""Offline tests on synthetic data (no network / yfinance needed)."""
import numpy as np
import pandas as pd
import pytest

from pairs_trading import (backtest_window, eg_test, half_life, performance_metrics,
                           screen_pairs, trade_log, walk_forward)


@pytest.fixture
def synthetic_logp():
    """y is a random walk; x = 0.1 + 1.2*y + AR(1) noise (cointegrated);
    w is an independent random walk (not cointegrated with either)."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    n = len(dates)
    y = 4 + np.cumsum(rng.normal(0, 0.01, n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = 0.9 * s[t - 1] + rng.normal(0, 0.01)
    x = 0.1 + 1.2 * y + s
    w = 4 + np.cumsum(rng.normal(0, 0.01, n))
    return pd.DataFrame({"X": x, "Y": y, "W": w}, index=dates)


def test_eg_test_detects_cointegration(synthetic_logp):
    r = eg_test(synthetic_logp["X"], synthetic_logp["Y"])
    assert r["p-value"] < 0.01
    assert r["beta_hat"] == pytest.approx(1.2, abs=0.05)


def test_half_life_matches_ar1(synthetic_logp):
    # phi = 0.9  ->  half-life = ln(0.5)/ln(0.9) ~ 6.6 days
    assert half_life(synthetic_logp["X"], synthetic_logp["Y"]) == pytest.approx(6.6, abs=1.5)


def test_screen_pairs_ranks_true_pair_first(synthetic_logp):
    res = screen_pairs(synthetic_logp)
    assert len(res) == 3
    assert set(res.loc[0, ["stock_a", "stock_b"]]) == {"X", "Y"}


def test_backtest_accounting(synthetic_logp):
    info, daily = backtest_window(synthetic_logp, "X", "Y",
                                  "2015-01-01", "2018-01-01", "2019-01-01", stop=4)
    assert info["traded"]
    assert info["n_trades"] > 0
    assert daily.index.min() >= pd.Timestamp("2018-01-01")
    assert daily.index.max() < pd.Timestamp("2019-01-01")
    assert np.allclose(daily["net"], daily["gross"] - daily["borrow"] - daily["tc"])
    assert info["net_pnl"] == pytest.approx(daily["net"].sum())
    # A mean-reverting spread with a known AR(1) structure should make money gross.
    assert info["gross_pnl"] > 0


def test_no_trading_when_not_cointegrated(synthetic_logp):
    info, daily = backtest_window(synthetic_logp, "X", "W",
                                  "2015-01-01", "2018-01-01", "2019-01-01", p_max=1e-12)
    assert not info["traded"]
    assert info["n_trades"] == 0
    assert (daily["position"] == 0).all()
    assert info["net_pnl"] == 0


def test_walk_forward_shapes(synthetic_logp):
    summary, daily = walk_forward(synthetic_logp, "X", "Y", form_years=2,
                                  trade_years=range(2018, 2021), stop=4)
    assert list(summary.index) == [2018, 2019, 2020]
    assert set(daily["year"]) == {2018, 2019, 2020}
    assert "return_%" in summary


def test_performance_metrics_known_values():
    daily = pd.DataFrame({"net": [0.0, -10.0, 30.0, -5.0, 0.0],
                          "position": [0, 1, 1, 0, 0]},
                         index=pd.bdate_range("2020-01-01", periods=5))
    m = performance_metrics(daily, capital=1_000)
    r = np.array([0, -0.01, 0.03, -0.005, 0])
    assert m["total_return_%"] == pytest.approx(1.5)
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert m["max_drawdown_%"] == pytest.approx(-1.0)   # the opening loss counts
    assert m["time_in_market_%"] == pytest.approx(40)
    assert m["n_trades"] == 1
    assert m["avg_trade_%"] == pytest.approx(1.5)


def test_trade_log_matches_backtest(synthetic_logp):
    summary, daily = walk_forward(synthetic_logp, "X", "Y", form_years=2,
                                  trade_years=range(2018, 2021), stop=4)
    trades = trade_log(daily)
    assert len(trades) == summary["n_trades"].sum()
    assert trades["net_pnl"].sum() == pytest.approx(summary["net_pnl"].sum())


def test_metrics_undefined_without_trades(synthetic_logp):
    _, daily = walk_forward(synthetic_logp, "X", "W", form_years=2,
                            trade_years=range(2018, 2021), p_max=1e-12)
    m = performance_metrics(daily)
    assert m["total_return_%"] == 0
    assert m["n_trades"] == 0
    assert np.isnan(m["sharpe"]) and np.isnan(m["win_rate_%"])
