# Assumptions and Limitations

## What the model is — and is not

- The Kalman filter here is a **standard linear Kalman filter** with a
  constant-velocity state. It is not an EKF or UKF, and the three are not
  interchangeable (see methodology.md → References).
- It extrapolates a local price+velocity trend. It has **no concept of
  valuation, earnings, macroeconomics, or mean reversion to fundamentals**.
  Long-horizon forecasts are linear extrapolations of recent drift.

## Known failure modes observed in this experiment

1. **Negative prices.** Linear extrapolation produced a negative 365-day
   forecast for AMD (-$194). Portfolio math clips predicted prices at $0;
   raw forecasts are preserved in CSVs. A production system should switch to
   log-price or returns-space filtering.
2. **Momentum chasing.** Configs selected on trending windows can project
   implausible moves (META +31% at 126d). Validation metrics expose this:
   directional accuracy ranged from 0.00 (V) to 1.00 (XOM, LLY, JPM) —
   on only 3 validation origins, so treat these as noisy.
3. **Small validation sample.** 8 origins total (5 tune / 3 validate) is a
   pragmatic compute trade-off, not a statistically powerful test. Results
   are indicative, not definitive.
4. **Underperformance vs naive baselines.** On the 126-day horizon the chosen
   Kalman config beat persistence/SMA-20 on only ~3 of 10 names (AAPL, XOM,
   JPM) and lost badly on AMD, AMZN, META, V, WMT, LLY by RMSE. The honest
   conclusion: this KF setup is **not reliably better than "price stays the
   same"** for most names at this horizon.

## Data and API caveats

- Yahoo Finance data may contain splits/dividends artifacts; we use raw
  `Close` (not adjusted) consistent with `stock_kalman.py`, and forward-fill
  missing days.
- `yfinance.info` fields (market cap, sector) are best-effort snapshots.
- Trading-day vs calendar-day distinction: horizons follow the spec's mapping
  (14 calendar ≈ 10 trading days, etc.). Target dates in forecasts are
  business days, not exact calendar dates.

## Portfolio caveats

- "Forecasted portfolio value" is a **model output, not a prediction of
  profit**. Expected ROI figures assume the chosen configs' forecasts are
  correct — which the validation results only partially support.
- Fractional shares assumed (fine for the hypothetical amounts; some brokers
  restrict fractions on less-liquid names).
- Minimum-variance and risk-parity weights use trailing 252-day covariance,
  which understates risk in regime changes (e.g., the current hawkish-Fed,
  semis-correction environment).
- Concentration: the performance-weighted strategy reached a 42% single-name
  weight — aggressive for a retail portfolio.

## Reproducibility

- Seeds: `config.SEED` per stock (`SEED + i*7919`); all sampling via
  `numpy.random.default_rng`.
- Rerun: `python run_all.py all` inside `stock_prediction_project/` with the
  project venv (`../.venv`). Requires network for the data stage only.
- The 5,000-config sweep is deterministic; pykalman is not used in the sweep
  (batched numpy engine, verified equivalent).
