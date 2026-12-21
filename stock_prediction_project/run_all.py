"""Orchestrator for the stock prediction experiment.

Stages (run independently or all):
  data        - download prices, select 10 companies
  experiments - 5,000 Kalman configs/stock, walk-forward backtesting
  portfolio   - allocation strategies for $200 / $1,000 / $5,000
  report      - summary CSVs, charts, documentation

Usage:  python run_all.py [data|experiments|portfolio|report|all]
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import pandas as pd

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(config.BASE_DIR, "experiment.log"),
                            mode="a"),
    ],
)
log = logging.getLogger("run_all")


def stage_data() -> list[str]:
    import data_collection
    data_collection.main()
    path = os.path.join(config.BASE_DIR, config.DIRS["processed"],
                        "selected_tickers.csv")
    return pd.read_csv(path)["ticker"].tolist()


def stage_experiments(tickers: list[str]) -> None:
    import experiments as exp

    chosen_rows, forecast_rows = [], []
    all_metrics = []
    baseline_frames = []
    for i, ticker in enumerate(tickers):
        t0 = time.time()
        seed = config.SEED + i * 7919  # deterministic per-ticker seed
        rec, metrics, cfg_df = exp.run_stock_experiments(ticker, seed)

        out = config.BASE_DIR
        rec.to_csv(os.path.join(out, config.DIRS["sim_results"],
                                f"{ticker}_simulations.csv"), index=False)
        metrics.to_csv(os.path.join(out, config.DIRS["comparisons"],
                                    f"{ticker}_config_metrics.csv"), index=False)
        cfg_df.to_csv(os.path.join(out, config.DIRS["comparisons"],
                                   f"{ticker}_configs.csv"), index=False)
        all_metrics.append(metrics.assign(ticker=ticker))

        # Rank configs, pick validated best, save top-10 for the report.
        best = exp.select_best_config(metrics)
        best_cfg = cfg_df[cfg_df.config_id == best["config_id"]].iloc[0]
        lookback = int(best_cfg["lookback"])
        chosen_rows.append({
            "ticker": ticker, **best,
            "lookback": lookback,
            "q_price": float(best_cfg["q_price"]),
            "q_vel": float(best_cfg["q_vel"]),
            "r": float(best_cfg["r"]),
            "p0": float(best_cfg["p0"]),
        })
        top = exp.score_configs(metrics, config.PRIMARY_HORIZON, "tune").head(10)
        top = top.merge(cfg_df, on="config_id")
        top.insert(0, "ticker", ticker)
        top.to_csv(os.path.join(out, config.DIRS["comparisons"],
                                f"{ticker}_top_configs.csv"), index=False)

        # Live forecast with the chosen config.
        fc = exp.live_forecast(ticker, pd.Series({
            "q_price": best_cfg["q_price"], "q_vel": best_cfg["q_vel"],
            "r": best_cfg["r"], "p0": best_cfg["p0"],
        }), lookback)
        fc.update({"config_id": best["config_id"], "lookback": lookback,
                   "val_score": best["val_score"],
                   "val_dir_acc": best["val_dir_acc"]})
        forecast_rows.append(fc)

        baseline_frames.append(exp.baseline_errors(ticker))
        log.info("%s finished in %.1fs -> config %d (val RMSE %.4g, dir %.3f)",
                 ticker, time.time() - t0, best["config_id"],
                 best["val_rmse"], best["val_dir_acc"])
        del rec  # free memory before next stock

    out = config.BASE_DIR
    pd.DataFrame(chosen_rows).to_csv(
        os.path.join(out, config.DIRS["comparisons"], "chosen_configs.csv"),
        index=False)
    pd.DataFrame(forecast_rows).to_csv(
        os.path.join(out, config.DIRS["reports"], "live_forecasts.csv"),
        index=False)
    pd.concat(all_metrics, ignore_index=True).to_csv(
        os.path.join(out, config.DIRS["comparisons"], "parameter_comparison.csv"),
        index=False)
    pd.concat(baseline_frames, ignore_index=True).to_csv(
        os.path.join(out, config.DIRS["comparisons"], "baseline_errors.csv"),
        index=False)
    log.info("experiments stage complete")


def stage_portfolio() -> None:
    import portfolio_analysis as pa
    forecasts = pa.load_forecasts()
    forecasts.to_csv(os.path.join(config.BASE_DIR, config.DIRS["reports"],
                                  "stock_forecast_summary.csv"), index=False)
    pa.save(forecasts)


def stage_report() -> None:
    import reporting
    reporting.build_reports()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", nargs="?", default="all",
                        choices=["data", "experiments", "portfolio", "report", "all"])
    args = parser.parse_args()

    tickers = None
    if args.stage in ("data", "all"):
        tickers = stage_data()
    if tickers is None:
        tickers = pd.read_csv(os.path.join(
            config.BASE_DIR, config.DIRS["processed"],
            "selected_tickers.csv"))["ticker"].tolist()
    if args.stage in ("experiments", "all"):
        stage_experiments(tickers)
    if args.stage in ("portfolio", "all"):
        stage_portfolio()
    if args.stage in ("report", "all"):
        stage_report()
    log.info("stage '%s' complete", args.stage)


if __name__ == "__main__":
    main()
