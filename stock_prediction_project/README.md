# Stock Prediction Project

Kalman-filter stock forecasting + portfolio optimization experiment built on
the existing `stock_kalman.py` model (unmodified, on branch
`experiment/stock-prediction-portfolio`).

## Layout

- `config.py` — all experiment parameters, seeds, paths
- `data_collection.py` — yfinance download + stock selection
- `kalman_engine.py` — batched constant-velocity KF (verified vs pykalman)
- `experiments.py` — 5,000 configs/stock, walk-forward backtesting
- `portfolio_analysis.py` — 5 allocation strategies × 3 investors
- `reporting.py` — summary CSVs and charts
- `run_all.py` — orchestrator (`python run_all.py all`)
- `data/`, `experiments/`, `portfolio_analysis/`, `reports/`, `documentation/`
  — outputs per spec

## Quick start

```bash
python -m venv ../.venv
../.venv/Scripts/pip install -r ../requirements.txt scipy   # Windows
../.venv/Scripts/python run_all.py all                        # from this dir
```

Start with `reports/final_investor_report.md`, then
`documentation/methodology.md` and `documentation/assumptions_and_limitations.md`.

Note: the largest raw outputs (`*_simulations.csv`,
`parameter_comparison.csv`, `*_config_metrics.csv`, ~500MB total) are
git-ignored but fully regenerable via `run_all.py`.
