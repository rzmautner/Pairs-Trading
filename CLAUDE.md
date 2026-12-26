# CLAUDE.md

Pairs-trading research project (student project, Python + Jupyter).

- Reusable logic lives in `src/pairs_trading/`; notebooks in `exploration/` and `backtesting/`
  are the narrative/analysis layer. When a notebook function gets reused, move it into the package.
- Install with `pip install -r requirements.txt` (editable install + dev deps) into `.venv`.
- Run `pytest` before committing. Tests use synthetic data only and must not need network access.
- Data comes from Yahoo Finance via `yfinance` (adjusted closes), and everything is done in log prices.
- Avoid look-ahead bias: parameters (β, μ, σ) are estimated on the formation window only and then frozen.
- Notebooks keep explanatory markdown (math in LaTeX) between code cells. Keep that style.

## Project recap (as of 2026-12-26)

Use this section instead of re-reading the repo. Open a source file only when the task touches it.
Never read `.ipynb` files whole (embedded PNGs are huge): extract cell sources and text outputs
with a short `json` script. Strategy rules and cost assumptions are in `README.md`.

### Package API (`src/pairs_trading/`, all exported from the top level)

- `load_log_prices(tickers, start, end, drop_missing=True)` -> DataFrame of log adjusted closes
- `eg_test(x, y)` -> dict with keys `EG stat`, `p-value`, `5% crit`, `mu_hat`, `beta_hat`, `R2`
- `half_life(x, y)` -> float, in trading days (AR(1) fit on the OLS spread)
- `screen_pairs(logp, group_of=None)` -> every pair, sorted by `pvalue`
- `backtest_window(logp, x, y, form_start, trade_start, trade_end, entry=2.0, z_exit=0.0, stop=None,
  capital=100_000, borrow_fee=0.003, tc_bps=5.0, p_max=0.05)` -> `(info, daily)`
- `walk_forward(logp, x, y, form_years, trade_years, **kw)` -> `(summary, daily)`, one window per year
- `performance_metrics(daily, capital=100_000)` -> Series: % returns, vol, Sharpe and its SE, max drawdown,
  time in market, win rate. All days count, returns are additive (fixed capital), no risk-free rate
- `trade_log(daily, capital=100_000)` -> one row per round-trip trade
- `PairsConfig(form_years, start_year, end_year, entry, z_exit, stop=4.0, year_end="keep", max_days, require_test, ...)`
  and `simulate(logp, x, y, cfg)` -> `(years, daily, trades)`: continuous engine used by the app.
  `year_end`: `keep` (entry β, μ, σ), `update` (new year's values), `close` (same as `walk_forward`)
- `verdict(...)`, `describe_trade(...)` -> plain-English text; `load_universe()` -> S&P 500 names and sectors
- `charts.py` (Plotly, imported separately, needs the `app` extra)

**App**: `app.py` (Streamlit, `streamlit run app.py`) holds only interface code; logic stays in the package.
`tests/test_app.py` drives it offline. Aim: simulated trading for people who don't code, with more strategies later.

`stop` defaults to `None`, but every result below uses `stop=4`. The notebooks still define their
own copies of these functions rather than importing the package, except that `hd-shw.ipynb` imports
the two metrics functions.

### Findings so far (data 2015-01-01 to 2024-12-31)

1. **KO-PEP** (`exploration/KO and PEP - exploration.ipynb`): β 0.805, EG τ = -2.994, p = 0.11.
   Not cointegrated. Deferred idea: retest on 2015-2020 only.
2. **Screen** (`exploration/pairs-screening.ipynb`): 52 large caps, 1326 pairs, 91 with p < 0.05
   vs about 66 expected by chance. Top: HD-SHW (0.0002), KO-DUK (0.0004), MSFT-HD (0.0007).
   Top pairs are mostly cross-sector. HD-LOW fails (p = 0.15).
3. **HD-SHW** full sample: β 0.941, p = 0.0002 (SHW on HD: 0.0003).
4. **HD-SHW walk-forward** (`backtesting/hd-shw.ipynb`), trading years 2018-2024, net P&L on $100k:

   | Formation | Years traded (net P&L) | Total |
   |---|---|---|
   | 1 yr | none (every p > 0.24) | $0 |
   | 2 yr | 2018 (+730), 2022 (+349) | +$1,079 |
   | 3 yr | 2019 (+6,486), 2021 (+3,825), 2022 (-1,209) | +$9,103 |

   Two trades in each traded year. Neither 2023 nor 2024 passes the test at any formation length.
5. **HD-SHW relative metrics** (2018-2024, idle days included):

   | Formation | Total return | Ann. return | Ann. vol | Sharpe (SE) | Max drawdown | In market |
   |---|---|---|---|---|---|---|
   | 2 yr | 1.08% | 0.15% | 4.92% | 0.03 (0.38) | -8.42% | 16.7% |
   | 3 yr | 9.10% | 1.30% | 4.66% | 0.28 (0.38) | -7.55% | 16.9% |

   Neither Sharpe is distinguishable from 0. Win rate is 50% in both. All three losing 3-yr trades
   were still open at year end and force-closed.
6. **HD-SHW year-end rule** (`simulate`, stop 4, 2018-2024, total net P&L):

   | Formation | close | keep | update |
   |---|---|---|---|
   | 2 yr | +$1,079 | +$479 | +$8,163 |
   | 3 yr | +$9,103 | +$1,013 | +$22,912 (Sharpe 0.52) |

   Results hinge on this rule with only 4-6 trades. `keep` is the default on principle, not on P&L:
   do not switch to `update` because it scored best.

### Caveats when interpreting results

- **Pair selection has look-ahead**: HD-SHW was picked with the full 2015-2024 sample, then
  backtested inside it. Only β, μ, σ are free of look-ahead.
- The screen has no multiple-testing correction, and its tests are correlated (shared stocks).
- Few trades (4 and 6 in total), so the totals are weak evidence. Formation lengths were
  compared on the same data.
- The only benchmark is an optional SPY line in the app.
- In `backtest_window`, entry has no upper bound (`simulate` has one): with |z| already above `stop`, a position opens and can be stopped next day.

### Open items

- Screening notebook: the HD-SHW subsample (2015-19 vs 2020-24) and half-life cells have saved
  `NameError` outputs from running out of order. Rerun top to bottom.
- `hd-shw.ipynb` has no written conclusion.
- App ideas agreed but not built: hidden "final exam" years revealed once settings are chosen, more
  strategies, a code-friendly mode. Before hosting it publicly, check Yahoo's terms and rate limits.

### Keeping this current

When a session changes results, the API or open items, update this recap and its date in place.
Keep it short, replace stale lines instead of appending a log, and leave git state to git.
