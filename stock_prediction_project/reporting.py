"""Stage 4: assemble reports, charts, and summary CSVs."""
import logging
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
import experiments as exp

log = logging.getLogger("reporting")


def _load(name: str, folder: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(config.BASE_DIR, folder, name))


def model_performance() -> pd.DataFrame:
    """Chosen-config validation metrics per stock x horizon, plus baselines."""
    chosen = _load("chosen_configs.csv", config.DIRS["comparisons"])
    rows = []
    for _, c in chosen.iterrows():
        t = c["ticker"]
        m = _load(f"{t}_config_metrics.csv", config.DIRS["comparisons"])
        cid = int(c["config_id"])
        sub = m[(m.config_id == cid) & (~m.is_tune)]
        for _, r in sub.iterrows():
            rows.append({
                "ticker": t, "config_id": cid, "lookback": c["lookback"],
                "horizon": f"{int(r.horizon_days)}d",
                "horizon_days": int(r.horizon_days),
                "val_mae": r.mae, "val_rmse": r.rmse, "val_mape": r.mape,
                "val_dir_acc": r.dir_acc,
                "mean_pred_return": r.mean_pred_return,
                "mean_actual_return": r.mean_actual_return,
            })
    perf = pd.DataFrame(rows)
    perf.to_csv(os.path.join(config.BASE_DIR, config.DIRS["reports"],
                             "model_performance.csv"), index=False)
    return perf


def baseline_comparison() -> pd.DataFrame:
    """Chosen Kalman config vs naive baselines (all on the same origins).

    Kalman numbers come from model_performance.csv (validation split);
    baselines were evaluated on all origins (they have no tuned parameters,
    so no tuning/validation distinction is needed).
    """
    base = _load("baseline_errors.csv", config.DIRS["comparisons"])
    # Restrict baselines to the same validation origins as the Kalman configs
    # (last ~40% of the evenly spaced origins) for an apples-to-apples compare.
    n_val = config.N_BACKTEST_ORIGINS - int(round(
        config.N_BACKTEST_ORIGINS * config.TUNE_FRACTION))
    val_idx = set()
    for t in base["ticker"].unique():
        oi = np.sort(base.loc[base.ticker == t, "origin_idx"].unique())
        val_idx.update(oi[-n_val:].tolist())
    base = base[base.origin_idx.isin(val_idx)]
    perf = _load("model_performance.csv", config.DIRS["reports"])
    days_to_name = {d: n for n, d in config.HORIZONS.items()}
    kal = perf.copy()
    kal["horizon"] = kal["horizon_days"].map(days_to_name)
    kal = kal.rename(columns={
        "val_mae": "mae", "val_rmse": "rmse", "val_mape": "mape",
        "val_dir_acc": "dir_acc",
    })[["ticker", "horizon", "horizon_days", "mae", "rmse", "mape", "dir_acc"]]
    kal["method"] = "kalman_chosen"
    kal = kal[["ticker", "method", "horizon", "horizon_days",
               "mae", "rmse", "mape", "dir_acc"]]

    b = base.copy()
    b["method"] = "baseline_" + b["baseline"]
    b_agg = b.groupby(["ticker", "method", "horizon", "horizon_days"]).agg(
        mae=("abs_error", "mean"),
        rmse=("abs_error", lambda s: float(np.sqrt((s ** 2).mean()))),
        mape=("pct_error", "mean"),
    ).reset_index()
    b_agg["dir_acc"] = np.nan
    out = pd.concat([kal, b_agg[
        ["ticker", "method", "horizon", "horizon_days",
         "mae", "rmse", "mape", "dir_acc"]]], ignore_index=True)
    out.to_csv(os.path.join(config.BASE_DIR, config.DIRS["reports"],
                            "baseline_comparison.csv"), index=False)
    return out


def stock_selection_table() -> pd.DataFrame:
    m = _load("candidate_metrics.csv", config.DIRS["processed"])
    sel = _load("selected_tickers.csv", config.DIRS["processed"])["ticker"].tolist()
    out = m[m["ticker"].isin(sel)].copy()
    out.to_csv(os.path.join(config.BASE_DIR, config.DIRS["reports"],
                            "stock_selection.csv"), index=False)
    return out


def forecast_charts() -> None:
    """One PNG per stock: price history + live Kalman forecast per horizon."""
    fc = _load("live_forecasts.csv", config.DIRS["reports"]).set_index("ticker")
    chart_dir = os.path.join(config.BASE_DIR, config.DIRS["charts"])
    os.makedirs(chart_dir, exist_ok=True)
    for t in fc.index:
        close = exp.load_prices(t)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(close.index, close.values, label="Actual close", lw=1)
        for hname, hdays in config.HORIZONS.items():
            p = fc.loc[t, f"{hname}_predicted_price"]
            td = pd.Timestamp(fc.loc[t, f"{hname}_target_date"])
            ax.plot([close.index[-1], td], [close.iloc[-1], p],
                    ls="--", marker="o", ms=3, label=f"KF {hname}")
        ax.set_title(f"{t} - Kalman forecasts (as of {fc.loc[t,'forecast_date']})")
        ax.set_ylabel("USD"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(chart_dir, f"{t}_forecast.png"), dpi=110)
        plt.close(fig)


def portfolio_chart() -> None:
    comp = _load("portfolio_comparison.csv", config.DIRS["portfolio"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for investor in config.INVESTORS:
        sub = comp[comp.investor == investor]
        axes[0].bar(sub.strategy, sub.expected_roi_pct, label=f"Investor {investor}")
    axes[0].set_title("Expected ROI by strategy (model predictions)")
    axes[0].tick_params(axis="x", rotation=30); axes[0].axhline(0, color="k", lw=0.5)
    axes[0].legend(fontsize=8)
    for investor in config.INVESTORS:
        sub = comp[comp.investor == investor]
        axes[1].bar(sub.strategy, sub.portfolio_vol_horizon, label=f"Investor {investor}")
    axes[1].set_title(f"Portfolio vol over {config.PORTFOLIO_HORIZON}d horizon")
    axes[1].tick_params(axis="x", rotation=30); axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(config.BASE_DIR, config.DIRS["charts"],
                             "portfolio_comparison.png"), dpi=110)
    plt.close(fig)


def build_reports() -> None:
    model_performance()
    baseline_comparison()
    stock_selection_table()
    forecast_charts()
    portfolio_chart()
    log.info("reports written to %s", os.path.join(config.BASE_DIR, config.DIRS["reports"]))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_reports()
