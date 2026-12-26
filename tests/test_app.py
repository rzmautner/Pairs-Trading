"""Drives the Streamlit app offline, with synthetic prices instead of Yahoo Finance."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).parents[1] / "app.py")


@pytest.fixture
def app(monkeypatch):
    import streamlit as st
    import yfinance as yf

    def download(tickers, start, end, **_):
        dates = pd.bdate_range(start, end, inclusive="left")
        rng = np.random.default_rng(0)
        base = 4 + np.cumsum(rng.normal(0, 0.01, len(dates)))
        noise = np.zeros(len(dates))
        for i in range(1, len(dates)):
            noise[i] = 0.95 * noise[i - 1] + rng.normal(0, 0.01)
        prices = {t: np.exp(base + noise * (i == 0)) for i, t in enumerate(tickers)}
        if "MMM" in tickers:
            prices["MMM"] = np.nan
        return pd.concat({"Close": pd.DataFrame(prices, index=dates)}, axis=1)

    monkeypatch.setattr(yf, "download", download)
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def test_shows_a_result(app):
    assert any(h.value.startswith(("Made", "Lost")) for h in app.header)
    assert len(app.metric) == 5


def test_presets_and_stop_stays_above_entry(app):
    app.button(key="preset_Active").click().run()
    assert (app.slider(key="entry").value, app.slider(key="stop").value) == (1.5, 5.0)
    app.slider(key="stop").set_value(3.0).run()
    app.slider(key="entry").set_value(4.0).run()
    assert not app.exception
    assert app.slider(key="stop").value == 4.5
    app.toggle(key="use_stop").set_value(False).run()
    assert not app.exception
    app.toggle(key="use_stop").set_value(True).run()
    assert not app.exception


def test_example_pairs(app):
    from pairs_trading import load_universe
    app.selectbox(key="sector_a").set_value("Energy").run()
    examples = [b.key for b in app.button if b.key and b.key.startswith("example_")]
    assert len(examples) == 6
    for key in examples:
        _, a, b = key.split("_")
        app.button(key=key).click().run()
        assert not app.exception and not app.error
        assert (app.selectbox(key="a").value, app.selectbox(key="b").value) == (a, b)
        assert {a, b} <= set(load_universe().index)


def test_swap_and_sector_filter(app):
    app.selectbox(key="sector_a").set_value("Energy").run()
    assert app.selectbox(key="a").value == "HD"             # filtering keeps the chosen stock
    next(b for b in app.button if "Swap" in b.label).click().run()
    assert not app.exception
    assert (app.selectbox(key="a").value, app.selectbox(key="b").value) == ("SHW", "HD")


@pytest.mark.parametrize("option", [0, 1, 2])
def test_year_end_options(app, option):
    app.radio(key="year_end").set_value(["keep", "update", "close"][option]).run()
    assert not app.exception and not app.error


def test_problems_get_a_message_not_a_crash(app):
    app.session_state["b"] = "HD"
    app.run()
    assert not app.exception and "different stocks" in app.info[0].value
    app.session_state["b"] = "MMM"
    app.run()
    assert not app.exception and "MMM" in app.error[0].value
