# Experiment Configuration

Machine-readable summary of everything needed to reproduce the run.
Canonical values live in `../config.py`; this file documents the effective
settings used for the committed outputs.

## Environment

- Python 3.12.10 (venv at `../.venv`)
- yfinance 1.9.0, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, matplotlib, pykalman
- OS: Windows; run from `stock_prediction_project/`

## Data

- Source: Yahoo Finance via `yfinance.download`, interval `1d`, ~4 years +
  buffer (1254 trading days per selected ticker as of 2026-12-18/21)
- Columns used: Open, High, Low, Close, Volume (+ derived indicators in
  `data/processed/*_processed.csv`)
- Candidates screened: 20 tickers (see `config.CANDIDATE_TICKERS`)
- Selected: AAPL, V, COST, XOM, LLY, AMD, AMZN, WMT, META, JPM

## Experiments

- Simulations per stock: 5,000 (total 50,000)
- Parameters per sim: lookback ∈ {126, 180, 252} trading days; q_price ∈
  logU(1e-3, 1e2); q_vel ∈ logU(1e-5, 1e1); r ∈ logU(1e-2, 1e4);
  p0 ∈ logU(1e-2, 1e3); initial velocity = 0
- Price normalization: `y = 100 * price / window_mean` per window
- Backtest origins: 8 per stock, evenly spaced; origins need 252d history
  before and 252 trading days after
- Split: first 5 origins tune, last 3 validation (60/40 walk-forward)
- Horizons (trading days): 10, 20, 126, 252 ↔ spec calendar labels
  14d/28d/180d/365d
- Config selection: top-25 by tuning score at 126d horizon → best validation
  score (score = RMSE/median(RMSE) − 0.5·(dir_acc − 0.5))
- Seed: 20261221 + stock_index·7919

## Portfolio

- Investors: A $200, B $1,000, C $5,000 (fractional shares)
- Valuation horizon: 126 trading days (~6 months)
- Covariance: trailing 252 daily returns, annualized; horizon vol =
  annual_vol·sqrt(126/252)
- Strategies: equal_weight, performance, risk_adjusted, min_volatility
  (SLSQP), diversified (inverse-vol, 25% cap)
- Predicted prices clipped at $0 for valuation only

## Outputs

| Path | Content |
|---|---|
| `data/raw/{T}_raw.csv` | OHLCV history |
| `data/processed/{T}_processed.csv` | + returns, volatility, SMA/EMA/MACD/RSI/OBV |
| `data/processed/candidate_metrics.csv` | selection metrics, all 20 candidates |
| `experiments/simulation_results/{T}_simulations.csv` | every config×origin×horizon record |
| `experiments/model_comparisons/{T}_config_metrics.csv` | per-config metrics |
| `experiments/model_comparisons/{T}_top_configs.csv` | top-10 tuning configs |
| `experiments/model_comparisons/{T}_configs.csv` | sampled parameter table |
| `experiments/model_comparisons/chosen_configs.csv` | selected config per stock |
| `experiments/model_comparisons/parameter_comparison.csv` | all metrics, all stocks |
| `experiments/model_comparisons/baseline_errors.csv` | persistence & SMA-20 errors |
| `portfolio_analysis/investor_{200,1000,5000}.csv` | per-stock allocation detail |
| `portfolio_analysis/portfolio_comparison.csv` | strategy summary per investor |
| `reports/stock_forecast_summary.csv` | live forecasts per horizon |
| `reports/live_forecasts.csv` | same + chosen-config metadata |
| `reports/model_performance.csv` | validation metrics per stock×horizon |
| `reports/baseline_comparison.csv` | Kalman vs naive baselines |
| `reports/stock_selection.csv` | selection metrics for the 10 picks |
| `reports/qualitative_market_analysis.csv` | qualitative notes per holding |
| `reports/charts/*.png` | forecast + portfolio charts |
| `experiment.log` | run log |
