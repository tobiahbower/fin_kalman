"""Stage 2: run 5,000 Kalman filter simulations per stock with walk-forward
backtesting, then evaluate and rank configurations.

For every sampled configuration we replay the filter over the trailing
look-back window ending at each backtest origin (no look-ahead: the filter
only sees prices up to the origin), forecast each horizon, and score the
forecast against the realized price. Origins are split chronologically into
a tuning set and a held-out validation set to limit overfitting.
"""
import logging
import os

import numpy as np
import pandas as pd

import config
import kalman_engine as ke

log = logging.getLogger("experiments")

HORIZON_ITEMS = [(name, days) for name, days in config.HORIZONS.items()]
H_DAYS = [d for _, d in HORIZON_ITEMS]


def load_prices(ticker: str) -> pd.Series:
    path = os.path.join(config.BASE_DIR, config.DIRS["processed"],
                        f"{ticker}_processed.csv")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    close = df["Close"].astype(float).ffill().dropna()
    return close


def pick_origins(n_obs: int) -> np.ndarray:
    """Evenly spaced backtest origins; need max_lookback history before and
    max horizon after each origin."""
    lo = max(config.LOOKBACK_CHOICES) - 1
    hi = n_obs - 1 - max(H_DAYS)
    if hi <= lo:
        raise ValueError(f"not enough data for backtesting: n_obs={n_obs}")
    return np.linspace(lo, hi, config.N_BACKTEST_ORIGINS).round().astype(int)


def run_stock_experiments(ticker: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Returns (records_df, config_metrics_df, configs_df) for one ticker."""
    rng = np.random.default_rng(seed)
    close = load_prices(ticker)
    prices = close.values.astype(float)
    dates = close.index
    n_obs = len(prices)
    origins = pick_origins(n_obs)
    n_tune = int(round(config.N_BACKTEST_ORIGINS * config.TUNE_FRACTION))
    tune_mask = np.zeros(len(origins), dtype=bool)
    tune_mask[:n_tune] = True

    cfg = ke.sample_configs(config.N_SIMULATIONS, rng)
    log.info("%s: %d configs, %d origins (%d tune / %d val), %d obs",
             ticker, config.N_SIMULATIONS, len(origins), n_tune,
             len(origins) - n_tune, n_obs)

    records = []
    for L in config.LOOKBACK_CHOICES:
        idx = np.where(cfg["lookback"] == L)[0]
        if len(idx) == 0:
            continue
        Q, R, P0 = ke.configs_to_arrays(cfg, idx)
        for oi, o in enumerate(origins):
            window = prices[o - L + 1:o + 1]
            y, scale = ke.normalize_window(window)
            m, _ = ke.batched_filter(y, Q, R, P0)
            preds = ke.forecast_prices(m, H_DAYS) * scale  # back to dollars
            actuals = prices[o + np.asarray(H_DAYS)]
            last_price = prices[o]
            for hi_, (hname, hdays) in enumerate(HORIZON_ITEMS):
                pred = preds[:, hi_]
                act = actuals[hi_]
                act_arr = np.full(len(idx), act)
                last_arr = np.full(len(idx), last_price)
                pred_ret = pred / last_arr - 1.0
                act_ret = act_arr / last_arr - 1.0
                records.append(pd.DataFrame({
                    "ticker": ticker,
                    "config_id": idx,
                    "lookback": L,
                    "q_price": cfg["q_price"][idx],
                    "q_vel": cfg["q_vel"][idx],
                    "r": cfg["r"][idx],
                    "p0": cfg["p0"][idx],
                    "origin_idx": o,
                    "origin_date": pd.Timestamp(dates[o]).date().isoformat(),
                    "is_tune": bool(tune_mask[oi]),
                    "horizon": hname,
                    "horizon_days": hdays,
                    "predicted_price": pred.astype(np.float64),
                    "actual_price": act_arr,
                    "abs_error": np.abs(pred - act_arr),
                    "pct_error": np.abs(pred / act_arr - 1.0) * 100.0,
                    "pred_return": pred_ret,
                    "actual_return": act_ret,
                    "direction_correct": (np.sign(pred_ret) == np.sign(act_ret)),
                }))
        log.info("%s: lookback %d done", ticker, L)

    rec = pd.concat(records, ignore_index=True)
    rec["abs_pct_error"] = rec["pct_error"]
    metrics = _config_metrics(rec)
    cfg_df = pd.DataFrame(cfg)
    return rec, metrics, cfg_df


def _config_metrics(rec: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-config, per-horizon, per-split metrics."""
    g = rec.groupby(["config_id", "horizon_days", "is_tune"], sort=True)
    agg = g.agg(
        n_obs=("pct_error", "size"),
        mae=("abs_error", "mean"),
        rmse=("abs_error", lambda s: float(np.sqrt(np.mean(s ** 2)))),
        mape=("pct_error", "mean"),
        dir_acc=("direction_correct", "mean"),
        mean_pred_return=("pred_return", "mean"),
        mean_actual_return=("actual_return", "mean"),
        mean_abs_pct_error=("pct_error", "mean"),
    ).reset_index()
    return agg


def score_configs(metrics: pd.DataFrame, horizon: int, split: str) -> pd.DataFrame:
    """Per-config score for one horizon+split: lower is better.

    Combines normalized RMSE and directional accuracy so neither dominates.
    """
    sub = metrics[(metrics.horizon_days == horizon) &
                  (metrics.is_tune == (split == "tune"))].copy()
    sub["rmse_rel"] = sub["rmse"] / sub["rmse"].median()
    sub["score"] = sub["rmse_rel"] - 0.5 * (sub["dir_acc"] - 0.5)
    return sub.sort_values("score")


def select_best_config(metrics: pd.DataFrame, horizon: int = None) -> dict:
    """Pick a config: rank on tuning origins, validate on held-out origins.

    Take the top 25 by tuning score at the primary horizon, then choose the
    one with the best validation score -- reduces selection overfitting.
    """
    h = horizon or config.PRIMARY_HORIZON
    tune_rank = score_configs(metrics, h, "tune")
    top_ids = tune_rank.head(25)["config_id"].tolist()
    val = metrics[(metrics.horizon_days == h) & (~metrics.is_tune) &
                  (metrics.config_id.isin(top_ids))].copy()
    val["rmse_rel"] = val["rmse"] / val["rmse"].median()
    val["score"] = val["rmse_rel"] - 0.5 * (val["dir_acc"] - 0.5)
    best = val.sort_values("score").iloc[0]
    return {
        "config_id": int(best["config_id"]),
        "tune_score": float(tune_rank[tune_rank.config_id == best["config_id"]]
                            ["score"].iloc[0]),
        "val_score": float(best["score"]),
        "val_rmse": float(best["rmse"]),
        "val_mape": float(best["mape"]),
        "val_dir_acc": float(best["dir_acc"]),
    }


def live_forecast(ticker: str, cfg_row: pd.Series, lookback: int) -> dict:
    """Filter the trailing `lookback` window ending at the latest price and
    forecast each horizon. Returns normalized-scale predictions in dollars."""
    close = load_prices(ticker)
    prices = close.values.astype(float)
    window = prices[-lookback:]
    y, scale = ke.normalize_window(window)
    Q = np.zeros((1, 2, 2))
    Q[0, 0, 0] = cfg_row["q_price"]
    Q[0, 1, 1] = cfg_row["q_vel"]
    R = np.array([cfg_row["r"]])
    P0 = np.array([cfg_row["p0"]])
    m, _ = ke.batched_filter(y, Q, R, P0)
    preds = ke.forecast_prices(m, H_DAYS)[0] * scale
    current = float(prices[-1])
    kalman_now = float(m[0, 0] * scale)
    out = {"ticker": ticker, "current_price": current,
           "kalman_current_estimate": kalman_now, "forecast_date":
           str(close.index[-1].date())}
    for (hname, hdays), p in zip(HORIZON_ITEMS, preds):
        # h trading days ahead -> approximate future business date
        fdate = pd.bdate_range(close.index[-1], periods=hdays + 1)[-1]
        out[f"{hname}_predicted_price"] = float(p)
        out[f"{hname}_predicted_return"] = float(p / current - 1.0)
        out[f"{hname}_target_date"] = str(fdate.date())
    return out


def baseline_errors(ticker: str) -> pd.DataFrame:
    """Persistence (last price) and SMA-20-flat baselines on the same
    origins/horizons, for honest comparison."""
    close = load_prices(ticker)
    prices = close.values.astype(float)
    sma20 = pd.Series(prices).rolling(20).mean().values
    origins = pick_origins(len(prices))
    rows = []
    for o in origins:
        for hname, h in HORIZON_ITEMS:
            act = prices[o + h]
            for bname, pred in [("persistence", prices[o]),
                                ("sma20_flat", sma20[o])]:
                if np.isnan(pred):
                    continue
                rows.append({
                    "ticker": ticker, "baseline": bname,
                    "origin_idx": int(o),
                    "origin_date": str(pd.Timestamp(close.index[o]).date()),
                    "horizon": hname, "horizon_days": h,
                    "predicted_price": float(pred),
                    "actual_price": float(act),
                    "abs_error": abs(pred - act),
                    "pct_error": abs(pred / act - 1.0) * 100.0,
                })
    return pd.DataFrame(rows)
