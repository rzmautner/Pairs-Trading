# CLAUDE.md

Pairs-trading research project (student project, Python + Jupyter).

- Reusable logic lives in `src/pairs_trading/`; notebooks in `exploration/` and `backtesting/`
  are the narrative/analysis layer. When a notebook function gets reused, move it into the package.
- Install with `pip install -r requirements.txt` (editable install + dev deps) into `.venv`.
- Run `pytest` before committing. Tests use synthetic data only and must not need network access.
- Data comes from Yahoo Finance via `yfinance` (adjusted closes), and everything is done in log prices.
- Avoid look-ahead bias: parameters (β, μ, σ) are estimated on the formation window only and then frozen.
- Notebooks keep explanatory markdown (math in LaTeX) between code cells. Keep that style.
