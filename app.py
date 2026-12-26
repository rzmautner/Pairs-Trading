"""Pair Trading Lab: backtest a pairs trade without writing code.

Run with:  streamlit run app.py
"""
from datetime import date

import pandas as pd
import streamlit as st

from pairs_trading import (PairsConfig, describe_trade, load_log_prices, load_universe,
                           performance_metrics, simulate, verdict)
from pairs_trading import charts
from pairs_trading.explain import REASONS, money

PRESETS = {"Cautious": (2.5, 3.5), "Balanced": (2.0, 4.0), "Active": (1.5, 5.0)}
YEAR_END = {"keep": "Keep it open, with its original yardstick",
            "update": "Keep it open, but update the yardstick",
            "close": "Close it"}
EXAMPLES = [("🔨 Home Depot + Sherwin-Williams", "HD", "SHW"),
            ("⚡ Coca-Cola + Duke Energy", "KO", "DUK"),
            ("💻 Apple + Microsoft", "AAPL", "MSFT"),
            ("🥤 Coca-Cola + PepsiCo", "KO", "PEP"),
            ("💳 Visa + Mastercard", "V", "MA"),
            ("🛢️ ExxonMobil + Chevron", "XOM", "CVX")]
ANY = "All sectors"
DEFAULTS = {"a": "HD", "b": "SHW", "sector_a": ANY, "sector_b": ANY, "entry": 2.0, "stop": 4.0,
            "use_stop": True, "forms": [2, 3], "tried": set()}

st.set_page_config(page_title="Pair Trading Lab", page_icon="⚖️", layout="wide")
ss = st.session_state
for k, v in DEFAULTS.items():
    ss.setdefault(k, v)


@st.cache_data(ttl=24 * 3600, show_spinner="Getting prices from Yahoo Finance…")
def get_prices(tickers, start, end):
    return load_log_prices(tickers, start=start, end=end, drop_missing=False)


@st.cache_data(show_spinner="Running the backtest…", max_entries=200)
def run(_logp, x, y, data_key, settings):
    cfg = PairsConfig(**dict(settings))
    years, daily, trades = simulate(_logp, x, y, cfg)
    return years, daily, trades, performance_metrics(daily, cfg.capital)


def swap():
    ss.a, ss.b = ss.b, ss.a
    ss.sector_a, ss.sector_b = ss.sector_b, ss.sector_a


def use_preset(name):
    ss.entry, ss.stop = PRESETS[name]
    ss.use_stop = True


def use_example(a, b):
    ss.a, ss.b = a, b
    ss.sector_a = ss.sector_b = ANY


universe = load_universe()


def label(ticker):
    return f"{ticker} · {universe.at[ticker, 'name']}" if ticker in universe.index else ticker


def stock_picker(col, title, key):
    sector = col.selectbox(f"{title}: sector", [ANY, *sorted(universe["sector"].unique())],
                           key=f"sector_{key}")
    options = list(universe.index if sector == ANY else universe.index[universe["sector"] == sector])
    if ss[key] and ss[key] not in options:      # never drop the current choice
        options.insert(0, ss[key])
    pick = col.selectbox(title, options, key=key, format_func=label, accept_new_options=True,
                         help="Type to search. Not in the list? Type any Yahoo Finance ticker "
                              "and press Enter.")
    return (pick or "").strip().upper()


# ---------------------------------------------------------------- settings
with st.sidebar:
    st.header("Your strategy")
    st.caption("Pairs trading: bet that two linked stocks return to their usual gap.")

    st.subheader("How bold?")
    for name, levels in PRESETS.items():
        chosen = ss.use_stop and (ss.entry, ss.stop) == levels
        st.button(f"{name}: open at {levels[0]:g}, stop at {levels[1]:g}", key=f"preset_{name}",
                  on_click=use_preset, args=(name,), width="stretch",
                  type="primary" if chosen else "secondary")
    entry = st.slider("Open a trade when the gap reaches", 1.0, 4.0, step=0.25, key="entry",
                      help="Measured in z: how many typical wobbles away from normal the gap is. "
                           "Lower = more trades. Higher = fewer, more extreme ones.")
    use_stop = st.toggle("Use a stop loss", key="use_stop")
    if use_stop:
        ss.stop = max(ss.stop, entry + 0.5)     # the stop must stay above the entry level
        stop = st.slider("Give up when the gap reaches", entry + 0.5, 8.0, step=0.25, key="stop",
                         help="Higher = more patience and fewer stop-outs, but bigger losses "
                              "when one happens.")
    else:
        stop = None

    st.subheader("When?")
    this_year = date.today().year
    start_year, end_year = st.slider("Years to trade", 2000, this_year, (2018, 2024))
    forms = st.pills("Years to learn from before each trading year", [1, 2, 3, 4, 5],
                     selection_mode="multi", key="forms",
                     help="Each January the strategy studies this many past years, and only those. "
                          "Pick several to compare.")

    with st.expander("More settings"):
        capital = st.number_input("Position size ($)", 1_000, 10_000_000, 100_000, step=10_000,
                                  help="Money in both stocks combined, for every trade.")
        year_end = st.radio("If a trade is open on 31 December", list(YEAR_END),
                            key="year_end",
                            format_func=YEAR_END.get,
                            help="Each January the strategy re-learns what a normal gap is (its "
                                 "yardstick). Updating can move the stop loss of an open trade.")
        z_exit = st.slider("Take profit when the gap shrinks to", 0.0, 0.75, 0.0, step=0.25)
        limit = st.toggle("Limit how long a trade can last")
        max_days = st.slider("Maximum trading days", 5, 250, 60, step=5) if limit else None
        require_test = not st.toggle(
            "Trade even if the pair fails the link test",
            help="For experimenting. Without evidence of a link, there is little reason to expect "
                 "the gap to close.")
        tc_bps = st.number_input("Trading cost per side (bps)", 0.0, 100.0, 5.0,
                                 help="1 bp = 0.01% of the amount traded.")
        fee = st.number_input("Yearly fee for shorting (%)", 0.0, 50.0, 0.3, step=0.1)

# ---------------------------------------------------------------- stocks
st.title("⚖️ Pair Trading Lab")
st.write("Pick two stocks and see how a simulated pairs trade would have gone, using only "
         "information available at the time.")

for col, (title, text) in zip(st.columns(3), [
        ("1. Learn", "Each January, the strategy studies past prices to find the usual gap between "
                     "the two stocks, and tests whether they are really linked."),
        ("2. Open", "When the gap gets unusually wide, it buys the stock that looks cheap and "
                    "shorts the one that looks expensive."),
        ("3. Close", "It takes profit when the gap returns to normal, or gives up at the stop loss "
                     "if the gap keeps growing.")]):
    with col.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(text)

with st.expander("📖 Key terms"):
    st.markdown("""
- **Gap (z):** how far apart the two stocks are compared with normal. 0 is normal; 2 is unusually wide.
- **Shorting:** selling borrowed shares, which makes money if the price falls.
- **Stop loss:** the gap at which the strategy accepts a loss and closes the trade.
- **Learning period:** the past years studied before each trading year. The strategy never sees the future.
- **Link test:** checks whether the gap tends to return to normal (an Engle-Granger cointegration test).
  If a pair fails, no new trades open that year.
""")

st.markdown("**Start with an example, or choose your own pair below**")
for row in (EXAMPLES[:3], EXAMPLES[3:]):
    for col, (name, a, b) in zip(st.columns(3), row):
        col.button(name, key=f"example_{a}_{b}", on_click=use_example, args=(a, b), width="stretch",
                   type="primary" if (ss.a, ss.b) == (a, b) else "secondary")
st.caption("Examples are familiar names, not recommendations. HD + SHW and KO + DUK were found by "
           "searching 2015–2024 prices, so their results over those years benefit from hindsight.")

left, middle, right = st.columns([5, 1, 5], vertical_alignment="bottom")
x = stock_picker(left, "First stock", "a")
middle.button("⇄ Swap", on_click=swap, width="stretch",
              help="The first stock is measured against the second, so swapping them can change "
                   "the result.")
y = stock_picker(right, "Second stock", "b")

if not x or not y or x == y:
    st.info("Choose two different stocks to start.")
    st.stop()
if not forms:
    st.info("Choose at least one learning period in the sidebar.")
    st.stop()
if x in universe.index and y in universe.index:
    sx, sy = universe.at[x, "sector"], universe.at[y, "sector"]
    if sx == sy:
        st.caption(f"🔗 **Same sector** ({sx}). Similar businesses have a natural reason to move together.")
    else:
        st.caption(f"🔀 **Cross-sector** ({sx} and {sy}). Ask yourself why these two should move "
                   "together: links without a reason are more often chance.")

forms = sorted(forms)
start, end = f"{start_year - max(forms)}-01-01", f"{end_year + 1}-01-01"
try:
    logp = get_prices((x, y), start, end)
except Exception as e:                          # yfinance raises many different types
    st.error(f"Couldn't get prices for {x} and {y}. Check the tickers and your internet "
             f"connection, then try again.\n\nDetails: {e}")
    st.stop()
if logp.empty:
    st.error(f"Yahoo Finance has no days with prices for both {x} and {y} in this period. "
             "Check the tickers or choose later years.")
    st.stop()

settings = dict(start_year=start_year, end_year=end_year, entry=entry, z_exit=z_exit, stop=stop,
                year_end=year_end, max_days=max_days, require_test=require_test,
                capital=capital, borrow_fee=fee / 100, tc_bps=tc_bps)
try:
    results = {L: run(logp, x, y, (start, end, len(logp)),
                      tuple({**settings, "form_years": L}.items())) for L in forms}
except ValueError as e:
    st.error(str(e))
    st.stop()
ss.tried |= {(x, y, L, *settings.values()) for L in forms}

# ---------------------------------------------------------------- results
st.divider()
if len(forms) > 1:
    form = st.radio("Show results for", forms, index=len(forms) - 1, horizontal=True,
                    format_func=lambda L: f"{L}-year learning")
else:
    form = forms[0]
years, daily, trades, metrics = results[form]
cfg = PairsConfig(form_years=form, **settings)

headline, detail = verdict(x, y, cfg, years, trades, metrics)
st.header(headline)
st.write(detail)
if not require_test and not trades.empty and (years["status"] == "Failed test").any():
    st.warning("The link test is switched off, so this includes years when the pair failed it.")

traded = not trades.empty
for col, (name, value, tip) in zip(st.columns(5), [
        ("Total return", f"{metrics['total_return_%']:.1f}%", "Profit after costs ÷ position size."),
        ("Average per year", f"{metrics['ann_return_%']:.1f}%",
         "Days without a trade count as zero."),
        ("Worst drop", f"{metrics['max_drawdown_%']:.1f}%",
         "Largest fall from a previous high (maximum drawdown)."),
        ("Winning trades", f"{metrics['win_rate_%']:.0f}%" if traded else "–",
         "Share of trades that made money after costs."),
        ("Sharpe ratio", f"{metrics['sharpe']:.2f}" if traded else "–",
         "Return for the risk taken. Around 0 is no better than nothing; above 1 is good."
         + (f" Uncertainty: ± {metrics['sharpe_se']:.2f}." if traded else ""))]):
    col.metric(name, value, help=tip, border=True)

theme = "dark" if st.context.theme.type == "dark" else "light"
overview, one_trade, by_year, compare = st.tabs(
    ["📈 Overview", "🔍 Trade by trade", "🗓️ Year by year", "🆚 Compare"])

with overview:
    st.subheader("How the money grew")
    bench = None
    if st.toggle("Compare with an S&P 500 fund"):
        try:
            spy = get_prices(("SPY",), start, end)
            bench = spy.iloc[:, 0].loc[daily.index[0]:daily.index[-1]].apply("exp")
        except Exception:
            st.warning("Couldn't get S&P 500 prices.")
        st.caption("Not a like-for-like race: the fund is invested every day and rises and falls "
                   "with the market. A pairs trade tries to avoid that.")
    st.plotly_chart(charts.equity_chart({L: r[1] for L, r in results.items()}, capital, theme, bench),
                    theme=None, key="equity")
    st.subheader(f"The gap between {x} and {y}")
    st.caption(f"0 is the normal gap. Above 0, {x} looks expensive compared with {y}; below 0, it "
               "looks cheap. Shaded areas are trades. The line breaks where the yardstick changes.")
    st.plotly_chart(charts.spread_chart(daily, years, trades, cfg, x, y, theme),
                    theme=None, key="spread")

with one_trade:
    if not traded:
        st.info("There were no trades with these settings.")
    else:
        i = st.selectbox("Trade", range(len(trades)), format_func=lambda i: (
            f"{i + 1}. {trades.at[i, 'entry']:%d %b %Y} → {trades.at[i, 'exit']:%d %b %Y}   "
            f"({money(trades.at[i, 'net_pnl'])})"))
        t = trades.iloc[i]
        st.write(describe_trade(t, x, y).replace("$", r"\$"))
        c1, c2 = st.columns(2)
        c1.plotly_chart(charts.trade_gap_chart(daily, t, cfg, theme), theme=None, key="gap")
        c2.plotly_chart(charts.trade_price_chart(logp, t, x, y, theme), theme=None, key="prices")
        table = pd.DataFrame({
            "Opened": trades["entry"].dt.date, "Closed": trades["exit"].dt.date,
            "Bought": [x if s == "long spread" else y for s in trades["side"]],
            "Shorted": [y if s == "long spread" else x for s in trades["side"]],
            "Days": trades["days"], "Profit": trades["net_pnl"], "Return": trades["return_%"],
            "Why it closed": trades["reason"].map(REASONS)})
        table.index = table.index + 1
        st.dataframe(table, column_config={
            "Profit": st.column_config.NumberColumn(format="dollar"),
            "Return": st.column_config.NumberColumn(format="%.2f%%")})

with by_year:
    st.write("Before each year, the strategy tests whether the two stocks were linked in the "
             f"{form} year{'s' if form > 1 else ''} before it. It only opens trades if the test passes "
             f"(p-value below {cfg.p_max:g}).")
    by = pd.DataFrame({
        "Link test": years["status"].map({"Passed": "✅ Passed", "Failed test": "❌ Failed"})
                                    .fillna("⚠️ " + years["status"]),
        "p-value": years["p_value"], "Hedge ratio (β)": years["beta"],
        "Profit": daily["net"].groupby(daily.index.year).sum().reindex(years.index)})
    by.index = by.index.astype(str)
    st.dataframe(by, column_config={
        "p-value": st.column_config.NumberColumn(format="%.3f"),
        "Hedge ratio (β)": st.column_config.NumberColumn(format="%.2f",
            help=f"Dollars of {y} traded for each dollar of {x}."),
        "Profit": st.column_config.NumberColumn(format="dollar")})

with compare:
    st.dataframe(pd.DataFrame({f"{L}-year learning": {
        "Years that passed the link test": f"{(r[0]['status'] == 'Passed').sum()} of {len(r[0])}",
        "Trades": f"{len(r[2])}", "Profit": money(r[1]["net"].sum()),
        "Total return": f"{r[3]['total_return_%']:.2f}%",
        "Worst drop": f"{r[3]['max_drawdown_%']:.2f}%",
        "Sharpe ratio (± uncertainty)": (f"{r[3]['sharpe']:.2f} (± {r[3]['sharpe_se']:.2f})"
                                         if len(r[2]) else "–"),
        "Time in the market": f"{r[3]['time_in_market_%']:.0f}%"} for L, r in results.items()}))
    st.caption("Choosing the best column after seeing the results is hindsight. It says little "
               "about which will do best next.")

n = len(ss.tried)
st.divider()
st.caption(f"🎲 You've tried **{n} setup{'s' if n > 1 else ''}** this session. The more you try, the "
           "more likely one looks good by luck.")
st.caption("Simulation for learning, not investment advice. The stock list holds today's S&P 500 "
           "members, so it leaves out companies that failed, which flatters results.")
