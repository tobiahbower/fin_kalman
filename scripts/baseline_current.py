#!/usr/bin/env python3
"""
Baseline audit for the stock_prediction_project pipeline.

Runs the existing project with its current configuration (default:
`python run_all.py all`), captures the console output, then records an
audit of what was produced:

  - execution date, Python + package versions, command line
  - configuration parameters (stock_prediction_project/config.py)
  - the 10 selected tickers and per-ticker chosen KF configs
    (Q price / Q vel / R / P0 / lookback)
  - data date range covered by the processed CSVs
  - output locations (predictions, charts, reports)
  - current model performance (validation MAPE / directional accuracy vs
    naive baselines at the primary horizon)
  - any warnings or errors emitted during the run

Writes stock_prediction_project/documentation/baseline_audit.md.

Usage:
    python scripts/baseline_current.py                # run pipeline + audit
    python scripts/baseline_current.py --skip-run     # audit existing outputs
    python scripts/baseline_current.py --stage report # run one stage only

   / python scripts/baseline_current.py --plot AAPL # Works in VSC
    python .\baseline_current.py --plot AAPL # Works in Devin cause scripts is cd after fin_kalman/
    python scripts/baseline_current.py --plot TSLA --saveas tsla_baseline.png
"""

import argparse
import datetime as dt
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PROJECT_DIR = REPO_ROOT / "stock_prediction_project"
DOCS_DIR = PROJECT_DIR / "documentation"
RUN_LOG = PROJECT_DIR / "baseline_run.log"
AUDIT_PATH = DOCS_DIR / "baseline_audit.md"

PACKAGES = ["yfinance", "pandas", "numpy", "matplotlib", "pykalman",
            "scipy"]


def run_pipeline(stage: str) -> dict:
    """Run `python run_all.py <stage>` in stock_prediction_project.

    Returns dict with returncode, duration, log path, and captured
    warning/error lines.
    """
    cmd = [sys.executable, "run_all.py", stage]
    print(f"Running: {' '.join(cmd)}  (cwd={PROJECT_DIR})")
    t0 = dt.datetime.now()
    proc = subprocess.run(
        cmd, cwd=PROJECT_DIR, capture_output=True, text=True,
    )
    duration = dt.datetime.now() - t0
    output = (proc.stdout or "") + ("\n--- STDERR ---\n" + proc.stderr
                                    if proc.stderr else "")
    RUN_LOG.write_text(
        f"# command: {' '.join(cmd)}\n# cwd: {PROJECT_DIR}\n"
        f"# started: {t0.isoformat()}\n# duration: {duration}\n"
        f"# returncode: {proc.returncode}\n\n{output}",
        encoding="utf-8")
    print(f"Pipeline finished in {duration} (rc={proc.returncode}); "
          f"log -> {RUN_LOG}")

    issues = []
    for line in output.splitlines():
        low = line.lower()
        if any(k in low for k in ("warning", "error", "traceback",
                                  "exception", "failed")):
            issues.append(line.strip())
    return {"command": " ".join(cmd), "cwd": str(PROJECT_DIR),
            "started": t0.isoformat(), "duration": str(duration),
            "returncode": proc.returncode, "log": str(RUN_LOG),
            "issues": issues}


def package_versions() -> dict:
    vers = {"python": platform.python_version()}
    for pkg in PACKAGES:
        try:
            vers[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            vers[pkg] = "not installed"
    return vers


def load_config() -> dict:
    """Import the project's config module and dump its parameters."""
    sys.path.insert(0, str(PROJECT_DIR))
    try:
        import config  # noqa: E402  (project module)
    finally:
        sys.path.pop(0)
    keys = ["DATA_YEARS", "DATA_INTERVAL", "CANDIDATE_TICKERS", "N_STOCKS",
            "N_SIMULATIONS", "BASE_LOOKBACK_DAYS", "LOOKBACK_CHOICES",
            "HORIZONS", "PRIMARY_HORIZON", "N_BACKTEST_ORIGINS",
            "TUNE_FRACTION", "SEED", "Q_PRICE_RANGE", "Q_VEL_RANGE",
            "R_RANGE", "P0_RANGE", "INVESTORS", "PORTFOLIO_HORIZON",
            "MAX_WEIGHT_PER_STOCK", "VOL_LOOKBACK_DAYS"]
    out = {}
    for k in keys:
        v = getattr(config, k, None)
        out[k] = list(v) if isinstance(v, (list, tuple)) else \
            ({kk: vv for kk, vv in v.items()} if isinstance(v, dict) else v)
    return out


def _read_csv(rel: str):
    import pandas as pd
    path = PROJECT_DIR / rel
    return pd.read_csv(path) if path.exists() else None


def gather_results() -> dict:
    import pandas as pd

    res = {}
    proc_dir = "data/processed"
    comp_dir = "experiments/model_comparisons"
    rep_dir = "reports"
    port_dir = "portfolio_analysis"

    sel = _read_csv(f"{proc_dir}/selected_tickers.csv")
    res["tickers"] = sel["ticker"].tolist() if sel is not None else []

    chosen = _read_csv(f"{comp_dir}/chosen_configs.csv")
    res["chosen_configs"] = chosen

    # Data range across processed files.
    ranges = []
    for t in res["tickers"]:
        df = _read_csv(f"{proc_dir}/{t}_processed.csv")
        if df is not None and len(df):
            dates = pd.to_datetime(df["Date"])
            ranges.append((t, str(dates.min().date()),
                           str(dates.max().date()), len(df)))
    res["data_ranges"] = ranges

    res["live_forecasts"] = _read_csv(f"{rep_dir}/live_forecasts.csv")
    res["model_performance"] = _read_csv(f"{rep_dir}/model_performance.csv")
    res["baseline_comparison"] = _read_csv(
        f"{rep_dir}/baseline_comparison.csv")
    res["portfolio_comparison"] = _read_csv(
        f"{port_dir}/portfolio_comparison.csv")
    res["stock_selection"] = _read_csv(f"{rep_dir}/stock_selection.csv")

    charts = sorted(p.name for p in (PROJECT_DIR / "reports/charts")
                    .glob("*.png")) if (PROJECT_DIR / "reports/charts"
                                        ).exists() else []
    res["charts"] = charts
    return res


def _md_table(df, columns=None, floatfmt="{:.4g}") -> str:
    import pandas as pd
    if df is None or df.empty:
        return "_No data._\n"
    d = df[columns] if columns else df
    d = d.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda x: floatfmt.format(x)
                            if pd.notna(x) else "")
    try:
        return d.to_markdown(index=False) + "\n"
    except ImportError:
        return "```\n" + d.to_string(index=False) + "\n```\n"


def write_audit(run_info: dict | None, cfg: dict, res: dict) -> None:
    import pandas as pd  # noqa: F401  (used by _md_table)

    now = dt.datetime.now()
    vers = package_versions()

    lines = []
    a = lines.append
    a("# Baseline Audit — stock_prediction_project\n")
    a(f"**Execution date:** {now:%Y-%m-%d %H:%M}  ")
    a(f"**Pipeline run:** {'yes' if run_info else 'no (--skip-run)'}\n")

    a("## Environment\n")
    a("| Component | Version |")
    a("|---|---|")
    for k, v in vers.items():
        a(f"| {k} | {v} |")
    a("")

    a("## Execution command\n")
    if run_info:
        a(f"- Command: `{run_info['command']}`")
        a(f"- Working directory: `{run_info['cwd']}`")
        a(f"- Started: {run_info['started']}")
        a(f"- Duration: {run_info['duration']}")
        a(f"- Return code: {run_info['returncode']}")
        a(f"- Full log: `{run_info['log']}`")
    else:
        a("Pipeline was not re-run; audit reflects existing outputs.")
    a("")

    a("## Configuration parameters\n")
    a("From `stock_prediction_project/config.py`:\n")
    a("| Parameter | Value |")
    a("|---|---|")
    for k, v in cfg.items():
        a(f"| `{k}` | `{v}` |")
    a("")

    a("## Selected tickers\n")
    a(", ".join(res["tickers"]) if res["tickers"] else "_none_")
    a("")

    a("## Chosen Kalman configurations (per ticker)\n")
    a("Selected by walk-forward validation at the primary horizon "
      f"({cfg.get('PRIMARY_HORIZON')} trading days).\n")
    a(_md_table(res["chosen_configs"],
                ["ticker", "config_id", "lookback", "q_price", "q_vel",
                 "r", "p0", "val_score", "val_rmse", "val_mape",
                 "val_dir_acc"]))

    a("## Data coverage\n")
    a("| Ticker | First date | Last date | Rows |")
    a("|---|---|---|---|")
    for t, d0, d1, n in res["data_ranges"]:
        a(f"| {t} | {d0} | {d1} | {n} |")
    a("")

    a("## Output locations\n")
    a("| Artifact | Path |")
    a("|---|---|")
    a("| Predictions (live forecasts) | `reports/live_forecasts.csv` |")
    a("| Forecast summary | `reports/stock_forecast_summary.csv` |")
    a("| Model performance | `reports/model_performance.csv` |")
    a("| Baseline comparison | `reports/baseline_comparison.csv` |")
    a("| Portfolio comparison | `portfolio_analysis/portfolio_comparison.csv` |")
    a("| Per-investor allocations | `portfolio_analysis/investor_*.csv` |")
    a("| Stock selection metrics | `reports/stock_selection.csv` |")
    a(f"| Charts ({len(res['charts'])} PNGs) | `reports/charts/` |")
    a(f"| Run log | `{run_info['log'] if run_info else RUN_LOG}` |")
    a("")

    a("## Current model performance\n")
    a("Validation metrics for the chosen config per ticker at the primary "
      "horizon (~6 months), vs naive baselines on the same origins.\n")
    bc = res["baseline_comparison"]
    if bc is not None and not bc.empty:
        prim_days = cfg.get("PRIMARY_HORIZON")
        prim_name = next((n for n, d in (cfg.get("HORIZONS") or {})
                          .items() if d == prim_days), str(prim_days))
        sub = bc[bc["horizon"] == prim_name]
        a(f"### Horizon: {prim_name} ({prim_days} trading days)\n")
        a(_md_table(sub, ["ticker", "method", "mape", "dir_acc", "rmse"]))
    else:
        a("_baseline_comparison.csv not found._\n")

    a("### Portfolio expected values (model predictions)\n")
    a(_md_table(res["portfolio_comparison"],
                ["investor", "capital", "strategy", "expected_roi_pct",
                 "portfolio_vol_horizon", "max_weight"]))

    a("## Warnings and errors\n")
    if run_info and run_info["issues"]:
        a("Lines matching warning/error patterns in the pipeline log:\n")
        for line in run_info["issues"]:
            a(f"- `{line}`")
    elif run_info:
        a("None captured.")
    else:
        a("_Pipeline not run in this invocation._")
    a("")

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Audit written -> {AUDIT_PATH}")


# ---------------------------------------------------------------------------
# Single-stock findings plot
# ---------------------------------------------------------------------------

def plot_stock_finding(ticker: str, saveas: str | None = None):
    """Plot one stock's baseline findings and print a terminal summary.

    Shows actual close prices, a marker at each horizon's predicted price,
    the implied forecast path, and the chosen Kalman config's validation
    metrics. Reads existing pipeline outputs (no re-run required).
    """
    import matplotlib.pyplot as plt
    import pandas as pd

    sys.path.insert(0, str(PROJECT_DIR))
    try:
        import config  # noqa: E402
        import experiments as exp  # noqa: E402
    finally:
        sys.path.pop(0)

    fc_path = PROJECT_DIR / "reports/live_forecasts.csv"
    if not fc_path.exists():
        raise FileNotFoundError(
            f"{fc_path} not found - run the pipeline first "
            "(python scripts/baseline_current.py)")
    fc = pd.read_csv(fc_path).set_index("ticker")
    if ticker not in fc.index:
        raise KeyError(f"{ticker} not in live forecasts. Available: "
                       f"{', '.join(fc.index)}")
    row = fc.loc[ticker]

    chosen_path = PROJECT_DIR / "experiments/model_comparisons/" \
        "chosen_configs.csv"
    chosen = (pd.read_csv(chosen_path).set_index("ticker").loc[ticker]
              if chosen_path.exists() else None)

    close = exp.load_prices(ticker)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(close.index, close.values, label="Actual close", lw=1.2)

    fdate = pd.Timestamp(row["forecast_date"])
    ax.axvline(fdate, color="gray", ls="--", lw=1, alpha=0.7)
    ax.text(fdate, ax.get_ylim()[1], " forecast origin",
            fontsize=8, color="gray", va="top")

    pts_x, pts_y = [fdate], [float(close.iloc[-1])]
    for hname, hdays in config.HORIZONS.items():
        p = float(row[f"{hname}_predicted_price"])
        td = pd.Timestamp(row[f"{hname}_target_date"])
        ax.plot([pts_x[-1], td], [pts_y[-1], p], ls=":", color="tab:red",
                lw=1, alpha=0.7)
        ax.plot(td, p, marker="o", ms=5, color="tab:red",
                label=f"KF {hname}")
        pts_x.append(td)
        pts_y.append(p)
    ax.plot(pts_x, pts_y, ls="--", color="tab:red", lw=1.2,
            label="KF forecast path")

    ax.set_title(f"{ticker} - Kalman baseline forecast "
                 f"(as of {row['forecast_date']})")
    ax.set_ylabel("USD")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()

    if saveas:
        fig.savefig(saveas, dpi=150)
        print(f"Saved figure -> {saveas}")
    plt.show()

    # ---- terminal summary -------------------------------------------------
    print(f"\n=== {ticker} baseline findings ===")
    print(f"Current price        : ${float(row['current_price']):.2f}")
    print(f"Kalman estimate(now) : ${float(row['kalman_current_estimate']):.2f}")
    if chosen is not None:
        print(f"Chosen config        : id={int(chosen['config_id'])} "
              f"lookback={int(chosen['lookback'])}d "
              f"q_price={chosen['q_price']:.4g} q_vel={chosen['q_vel']:.4g} "
              f"r={chosen['r']:.4g} p0={chosen['p0']:.4g}")
        print(f"Validation @126d     : RMSE={chosen['val_rmse']:.4g} "
              f"MAPE={chosen['val_mape']:.2f}% "
              f"dir_acc={chosen['val_dir_acc']:.3f}")
    print("\nForecasts:")
    for hname, hdays in config.HORIZONS.items():
        p = float(row[f"{hname}_predicted_price"])
        ret = float(row[f"{hname}_predicted_return"]) * 100
        td = row[f"{hname}_target_date"]
        print(f"  +{hdays:>3}d ({td}): ${p:>10.2f}  ({ret:+.1f}%)")
    print("=" * 40)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--stage", default="all",
                        choices=["data", "experiments", "portfolio",
                                 "report", "all"],
                        help="Pipeline stage to run before auditing")
    parser.add_argument("--skip-run", action="store_true",
                        help="Audit existing outputs without re-running")
    parser.add_argument("--plot", metavar="TICKER", default=None,
                        help="Plot baseline findings for one ticker and "
                             "print a terminal summary (uses existing "
                             "outputs; does not re-run the pipeline)")
    parser.add_argument("--saveas", type=str, default=None,
                        help="With --plot: save the figure to this path")
    args = parser.parse_args()

    if args.plot:
        plot_stock_finding(args.plot.upper(), saveas=args.saveas)
        return

    run_info = None if args.skip_run else run_pipeline(args.stage)
    cfg = load_config()
    res = gather_results()
    write_audit(run_info, cfg, res)


if __name__ == "__main__":
    main()
