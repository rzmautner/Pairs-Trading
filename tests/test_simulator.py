"""Offline tests for the continuous simulator and its plain-English summaries."""
import numpy as np
import pandas as pd
import pytest

from pairs_trading import (PairsConfig, describe_trade, load_universe, performance_metrics,
                           simulate, trade_log, verdict, walk_forward)


def make_prices(end="2020-12-31", phi=0.97, seed=0, beta=1.2):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", end)
    y = 4 + np.cumsum(rng.normal(0, 0.01, len(dates)))
    s = np.zeros(len(dates))
    for t in range(1, len(dates)):
        s[t] = phi * s[t - 1] + rng.normal(0, 0.01)
    return pd.DataFrame({"X": 0.1 + beta * y + s, "Y": y}, index=dates)


def config(**kw):
    return PairsConfig(**{"form_years": 2, "start_year": 2018, "end_year": 2020,
                          "require_test": False, **kw})


@pytest.mark.parametrize("seed", range(3))
def test_close_mode_matches_walk_forward(seed):
    logp = make_prices(seed=seed)
    _, old = walk_forward(logp, "X", "Y", 2, range(2018, 2021), p_max=1.1)
    _, new, _ = simulate(logp, "X", "Y", config(year_end="close", stop=None))
    assert (old["position"] != 0).any()
    assert np.allclose(old["net"], new["net"])
    assert (old["position"].to_numpy() == new["position"].to_numpy()).all()


@pytest.mark.parametrize("mode", ["keep", "update", "close"])
def test_no_look_ahead(mode):
    """Changing every price after a date must not change anything up to that date."""
    logp = make_prices()
    cut = pd.Timestamp("2019-06-28")
    changed = logp.copy()
    after = changed.index > cut
    changed.loc[after] += np.random.default_rng(9).normal(0, 0.2, (after.sum(), 2))
    _, d1, _ = simulate(logp, "X", "Y", config(year_end=mode))
    _, d2, _ = simulate(changed, "X", "Y", config(year_end=mode))
    pd.testing.assert_frame_equal(d1.loc[:cut], d2.loc[:cut])


@pytest.mark.parametrize("mode", ["keep", "update", "close"])
def test_trades_add_up(mode):
    logp = make_prices(phi=0.985)
    _, daily, trades = simulate(logp, "X", "Y", config(year_end=mode, stop=3.0))
    log = trade_log(daily)
    assert len(trades) == len(log) > 0
    assert np.allclose(trades["net_pnl"], log["net_pnl"])
    assert (trades["days"].to_numpy() == log["days"].to_numpy()).all()
    assert trades["net_pnl"].sum() == pytest.approx(daily["net"].sum())
    assert (trades["z_signal"].abs().between(2.0, 3.0)).all()      # never opened beyond the stop


def stretched_over_year_end():
    """A spread that jumps in December 2018 and closes in February 2019."""
    logp = make_prices(phi=0.5)
    sd = (logp["X"] - 1.2 * logp["Y"]).loc["2016":"2017"].std()
    logp.loc["2018":, "X"] = 0.1 + 1.2 * logp.loc["2018":, "Y"]
    logp.loc["2018-12-10":"2019-02-15", "X"] += 3 * sd
    logp.loc["2019-02-16":, "X"] -= 0.5 * sd             # so that it clearly crosses 0
    return logp


def test_year_end_modes():
    logp = stretched_over_year_end()
    trades = {m: simulate(logp, "X", "Y", config(year_end=m, stop=8.0))[2].iloc[0]
              for m in ("keep", "update", "close")}
    assert trades["close"]["reason"] == "year end"
    assert trades["close"]["exit"] == pd.Timestamp("2018-12-31")
    for mode in ("keep", "update"):
        assert trades[mode]["reason"] == "target"
        assert trades[mode]["exit"].year == 2019
    _, daily, _ = simulate(logp, "X", "Y", config(year_end="keep", stop=8.0))
    held = daily.loc["2019-01-01":"2019-02-15"]
    assert (held["position"] == -1).all() and (held["scale"] == 2018).all()


def test_unfinished_trade_and_time_limit():
    logp = stretched_over_year_end()
    last = simulate(logp, "X", "Y", config(end_year=2018, stop=8.0))[2].iloc[-1]
    assert last["reason"] == "end of backtest"
    limited = simulate(logp, "X", "Y", config(stop=8.0, max_days=10))[2].iloc[0]
    assert (limited["reason"], limited["days"]) == ("time limit", 10)


def test_unusable_years_are_not_traded():
    years, daily, trades = simulate(make_prices(beta=-1.2), "X", "Y", config())
    assert (years["status"] == "No usable hedge").all()
    assert trades.empty and daily["net"].eq(0).all()
    years, _, _ = simulate(make_prices().loc["2016-06-01":], "X", "Y", config())
    assert years.loc[2018, "status"] == "Not enough history"
    assert years.loc[2019, "status"] != "Not enough history"


@pytest.mark.parametrize("bad", [dict(entry=2, stop=2), dict(entry=2, stop=1.5), dict(z_exit=2),
                                 dict(year_end="nope"), dict(start_year=2021)])
def test_bad_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        config(**bad)


def test_plain_english():
    logp = make_prices()
    cfg = config()
    years, daily, trades = simulate(logp, "X", "Y", cfg)
    headline, detail = verdict("X", "Y", cfg, years, trades, performance_metrics(daily))
    assert headline.startswith(("Made", "Lost")) and "trade" in detail
    assert "X" in describe_trade(trades.iloc[0], "X", "Y")
    strict = config(require_test=True, p_max=1e-12)
    years, daily, trades = simulate(logp, "X", "Y", strict)
    assert "stayed out" in verdict("X", "Y", strict, years, trades, performance_metrics(daily))[0]


def test_universe():
    u = load_universe()
    assert u.index.is_unique and len(u) > 450
    assert u.loc["HD", "sector"] == "Consumer Discretionary"
    assert not (u == "").any().any()
