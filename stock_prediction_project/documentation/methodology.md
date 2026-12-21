# Methodology

## Model

The experiment reuses the model implemented in `../stock_kalman.py` (left
unmodified on this branch):

- **Standard (linear) Kalman filter** — not an extended or unscented Kalman
  filter. The model is linear-Gaussian, so the standard KF is exact.
- State vector: `[price, velocity]` (constant-velocity / local-level-trend model)
- Transition: `F = [[1, 1], [0, 1]]`, observation: `H = [1, 0]`
- Initial state: `[first_observation, 0]`; initial covariance `P0 = p0 * I2`
- Process noise `Q = diag(q_price, q_vel)`, measurement noise `R = r` (scalar)

`kalman_engine.batched_filter` implements the identical recursion
(predict → update, simple covariance form) vectorized over thousands of
parameter configurations. Verified against `pykalman.KalmanFilter` to
~1e-14 on identical inputs.

### Normalization

`stock_kalman.py` applies the filter to raw dollar prices with fixed
`R = 1.0`, which is only meaningful near $1 noise. To compare configurations
across stocks priced from ~$120 to ~$1,300, each look-back window is normalized
to `y = 100 * price / window_mean` before filtering and forecasts are mapped
back to dollars. Noise parameters are therefore dimensionless and comparable
across tickers. This is a documented adaptation; the filter equations are
unchanged.

## Stock selection

20 large, liquid candidates were screened on measurable criteria
(`data/processed/candidate_metrics.csv`):

- 1-year and 6-month total return (momentum)
- Annualized volatility of daily returns (penalized in scoring)
- Average daily dollar volume > $500M (liquidity)
- Market cap > $50B (size)

Composite score = 0.5·rank(1y return) + 0.3·(1 − rank(volatility))
+ 0.2·rank(dollar volume), with a cap of 4 names per sector to preserve
industry diversification. Result (`data/processed/selected_tickers.csv`):
AAPL, V, COST, XOM, LLY, AMD, AMZN, WMT, META, JPM — spanning Technology,
Financial Services, Consumer Defensive/Cyclical, Energy, Healthcare, and
Communication Services.

## Simulation design

Per stock, 5,000 configurations are sampled with a deterministic seed
(`config.SEED + i*7919`):

| Parameter | Range (log-uniform) | Meaning |
|---|---|---|
| `lookback` | {126, 180, 252} trading days | filter window length |
| `q_price` | 1e-3 – 1e2 | process noise var, price state |
| `q_vel` | 1e-5 – 1e1 | process noise var, velocity state |
| `r` | 1e-2 – 1e4 | measurement noise variance |
| `p0` | 1e-2 – 1e3 | initial covariance scale |

Baseline look-back is 180 trading days per the spec; 126/252 are the
experiment's look-back variations.

## Backtesting (no look-ahead)

For each stock, 8 forecast origins are spaced evenly across the valid range
(each needs ≥252 days of history before and 252 trading days after). At every
origin the filter sees only prices up to that date; forecasts for horizons of
10, 20, 126, and 252 **trading days** (mapped from the spec's 14/28/180/365
**calendar-day** labels — see `config.HORIZONS`) are compared to realized
prices.

The first 5 origins (60%) form the **tuning set**; the last 3 are a held-out
**validation set**. Config selection ranks on tuning error, keeps the top 25,
then picks the best on validation — a simple walk-forward guard against
selecting on the same data used to optimize.

## Metrics

Per config × horizon × split: MAE, RMSE, MAPE, directional accuracy
(sign of predicted vs actual return), mean predicted/actual return.
Baselines (persistence = last price; SMA-20 flat) are scored on the same
validation origins.

## Portfolio construction

Forecasts at the 126-trading-day horizon drive expected values; fractional
shares are assumed. Historical covariance uses trailing 252-day daily returns
(annualized). Strategies: equal weight, performance-weighted (forecast return,
floored at 0), risk-adjusted (return/vol), minimum-variance (SLSQP, long-only,
sum=1), and diversified (inverse-volatility capped at 25%/name).

## References reviewed

1. arXiv:2404.16449 — uses a Kalman filter as a price-reversal/efficiency
   signal across markets; supports the view that KF-extracted trends can carry
   short-horizon information, but in a trading-signal context, not long-horizon
   price-level forecasting.
2. ResearchGate 395308379 — could not be fetched (HTTP 403); treated as
   supporting context only.
3. signalpop.com UKF article — uses an **unscented** Kalman filter with the
   same (price, velocity) state for stock prices. Our implementation is the
   **standard linear KF**, which is appropriate here because the model is
   linear; UKF would only matter for nonlinear state/measurement functions.
