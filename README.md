# Pairs Trading

Statistical-arbitrage research on US equities: find cointegrated stock pairs
(Engle–Granger), then backtest a z-score mean-reversion strategy walk-forward,
with no look-ahead.

## Project layout

```
exploration/
  KO and PEP - exploration.ipynb   # first pair: spread, EG test (p ≈ 0.11, not cointegrated)
  pairs-screening.ipynb            # all-pairs EG screen over ~50 large caps, HD–SHW picked
backtesting/
  hd-shw.ipynb                     # walk-forward backtest of HD–SHW, 2018–2024
src/pairs_trading/                 # reusable code pulled out of the notebooks
  data.py      load_log_prices()
  coint.py     eg_test(), half_life(), screen_pairs()
  backtest.py  backtest_window(), walk_forward()
  metrics.py   performance_metrics(), trade_log()
tests/                             # offline tests on synthetic cointegrated data
```

## Setup (VS Code, local)

1. Clone the repo and open the folder in VS Code:
   ```bash
   git clone https://github.com/rzmautner/Pairs-Trading.git
   ```
   ```bash
   code Pairs-Trading
   ```
2. Accept the recommended extensions (Python, Jupyter, Claude Code).
3. Create a virtual environment and install the project (Python ≥ 3.9):
   ```bash
   python3 -m venv .venv
   ```
   ```bash
   source .venv/bin/activate
   ```
   ```bash
   pip install -r requirements.txt
   ```
   On Windows, activate with `.venv\Scripts\activate` instead.
4. Open any notebook and pick the `.venv` kernel (top right).
5. Run the tests from the Testing panel, or with `pytest`.

## Using the package in notebooks

```python
from pairs_trading import load_log_prices, performance_metrics, trade_log, walk_forward

logp = load_log_prices(["HD", "SHW"], start="2015-01-01", end="2025-01-01")
summary, daily = walk_forward(logp, "HD", "SHW", form_years=2,
                              trade_years=range(2018, 2025), stop=4)
summary[["p_value", "traded", "n_trades", "net_pnl", "return_%"]]
performance_metrics(daily)   # % return, volatility, Sharpe, max drawdown, win rate
trade_log(daily)             # one row per round-trip trade
```

## Strategy (as implemented)

- **Formation** (1–3 years): EG test of `log x` on `log y`. Freeze β, μ and σ of the residual.
- **Trading** (next calendar year): only trade if the formation p < 0.05.
  z = (log x − β log y − μ) / σ. Enter at |z| > 2, exit at z crossing 0, optional stop at |z| > 4
  (after a stop, no re-entry until z is back inside ±2).
- **Execution**: signal at close t, trade at close t+1, force-flat at year end.
- **Costs**: 5 bps per side, 0.3% annual short-borrow fee, $100k gross exposure.
