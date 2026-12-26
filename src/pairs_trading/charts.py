"""Interactive Plotly charts for the app (needs the ``app`` extra)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", muted="#666666", grid="#e6e6e6", idle="#b8b8b8",
                  series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]),
    "dark": dict(surface="#191919", ink="#efefef", muted="#9c9c9c", grid="#333333", idle="#666666",
                 series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]),
}


def _rgba(hex_, alpha):
    return f"rgba({int(hex_[1:3], 16)},{int(hex_[3:5], 16)},{int(hex_[5:7], 16)},{alpha})"


def _layout(fig, c, height, ytitle, years=False):
    fig.update_layout(height=height, margin=dict(l=70, r=12, t=30, b=36), hovermode="x unified",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=c["muted"], size=13),
                      hoverlabel=dict(bgcolor=c["surface"], font_color=c["ink"]),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
    fig.update_yaxes(title=ytitle, gridcolor=c["grid"], zeroline=False)
    fig.update_xaxes(showgrid=False, linecolor=c["grid"], hoverformat="%d %b %Y")
    if years:       # "period" centres each label under its year instead of on 1 January
        fig.update_xaxes(dtick="M12", tickformat="%Y", ticklabelmode="period", showgrid=True,
                         gridcolor=c["grid"])
    return fig


def _level(fig, c, value, text):
    fig.add_hline(y=value, line=dict(color=c["muted"], width=1.5, dash="6px,4px"),
                  annotation=dict(text=text, font=dict(size=11, color=c["muted"])),
                  annotation_position="top left")


def equity_chart(runs: dict, capital: float, theme="light", benchmark: pd.Series | None = None):
    """Cumulative return per formation length. ``runs`` maps years -> daily frame."""
    c, fig = THEMES[theme], go.Figure()
    for L, daily in runs.items():
        fig.add_scatter(x=daily.index, y=100 * daily["net"].cumsum() / capital, mode="lines",
                        name=f"{L}-year learning", line=dict(color=c["series"][L - 1], width=2),
                        hovertemplate="%{y:.2f}%")
    if benchmark is not None:
        fig.add_scatter(x=benchmark.index, y=100 * (benchmark / benchmark.iloc[0] - 1), mode="lines",
                        name="S&P 500 fund (SPY)", line=dict(color=c["muted"], width=2),
                        hovertemplate="%{y:.1f}%")
    fig.add_hline(y=0, line=dict(color=c["muted"], width=1))
    fig.update_yaxes(ticksuffix="%")
    fig.update_layout(showlegend=True)
    return _layout(fig, c, 380, "Total return", years=True)


def spread_chart(daily, years, trades, cfg, x, y, theme="light"):
    """z-score over time, on the scale the strategy was using, with every trade shaded."""
    c, fig = THEMES[theme], go.Figure()
    active = (daily["position"] != 0) | daily.index.year.map(years["can_trade"]).to_numpy()
    run = ((active != active.shift()) | (daily["scale"] != daily["scale"].shift())).cumsum()
    for flag, name, colour in ((False, "Failed the test, no new trades", c["idle"]),
                               (True, "Watching or trading", c["series"][0])):
        xs, ys = [], []
        for _, d in daily[active == flag].groupby(run[active == flag]):
            xs += [*d.index, d.index[-1]]
            ys += [*d["z"], None]              # a gap wherever the scale changes
        if xs:
            fig.add_scatter(x=xs, y=ys, mode="lines", name=name, line=dict(color=colour, width=1.6),
                            connectgaps=False, hovertemplate="z = %{y:.2f}")

    shades = {"long spread": (f"Trade: buy {x}, short {y}", c["series"][2]),
              "short spread": (f"Trade: short {x}, buy {y}", c["series"][1])}
    for side, (name, colour) in shades.items():
        some = trades[trades["side"] == side]
        for _, t in some.iterrows():
            fig.add_vrect(x0=t["entry"], x1=t["exit"], fillcolor=_rgba(colour, 0.2), line_width=0,
                          layer="below")
        if len(some):
            fig.add_scatter(x=[None], y=[None], mode="markers", name=name,
                            marker=dict(symbol="square", size=12, color=_rgba(colour, 0.45)))
    fig.add_hline(y=0, line=dict(color=c["muted"], width=1))
    for s in (1, -1):
        _level(fig, c, s * cfg.entry, "entry")
        if cfg.stop is not None:
            _level(fig, c, s * cfg.stop, "stop loss")
    fig.update_layout(showlegend=True)
    return _layout(fig, c, 420, "Gap between the stocks (z)", years=True)


def trade_gap_chart(daily, trade, cfg, theme="light"):
    """z-score during one trade."""
    c, fig = THEMES[theme], go.Figure()
    d = daily.loc[trade["entry"]:trade["exit"], "z"].copy()
    d.iloc[-1] = trade["z_exit"]               # the closing day, still on the trade's own scale
    fig.add_scatter(x=d.index, y=d, mode="lines", line=dict(color=c["series"][0], width=2),
                    hovertemplate="z = %{y:.2f}", showlegend=False)
    fig.add_scatter(x=[d.index[0], d.index[-1]], y=[d.iloc[0], d.iloc[-1]], mode="markers+text",
                    text=["Open", "Close"], textposition="top center", hoverinfo="skip",
                    textfont=dict(color=c["ink"]), cliponaxis=False, showlegend=False,
                    marker=dict(size=10, color=c["series"][0], line=dict(color=c["surface"], width=2)))
    side = 1 if trade["side"] == "short spread" else -1
    _level(fig, c, side * cfg.z_exit, "target")
    if cfg.stop is not None:
        _level(fig, c, side * cfg.stop, "stop loss")
    return _layout(fig, c, 320, "Gap (z)")


def trade_price_chart(logp, trade, x, y, theme="light"):
    """Both stocks during one trade, as % change since it opened."""
    c, fig = THEMES[theme], go.Figure()
    d = logp.loc[trade["entry"]:trade["exit"], [x, y]]
    change = 100 * ((d - d.iloc[0]).apply("exp") - 1)
    for s, colour in ((x, c["series"][0]), (y, c["series"][1])):
        fig.add_scatter(x=change.index, y=change[s], mode="lines", name=s,
                        line=dict(color=colour, width=2), hovertemplate="%{y:+.1f}%")
    fig.add_hline(y=0, line=dict(color=c["muted"], width=1))
    fig.update_yaxes(ticksuffix="%")
    return _layout(fig, c, 320, "Price change since opening")
