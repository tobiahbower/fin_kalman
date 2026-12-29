#!/usr/bin/env python3
"""
Vary-lookback Kalman filter overlay.

For each lookback window, runs the same constant-velocity Kalman filter as
stock_kalman.py on the trailing window ENDING AT THE LATEST DATA POINT
("today"), then forecasts a fixed horizon forward from that same point.
Every lookback therefore shares the same prediction origin; only the amount
of history fed to the filter differs.

The plot is a spaghetti overlay: for each lookback, the ACTUAL closing prices
over its window are drawn in that lookback's color (this is the real stock
price, so it is not plotted separately), and the Kalman forecast continues
from today in the same color. A vertical line marks the last data point.

Lookback spec formats for --look-back:
    180              single value (calendar days)
    14,30,60,90      comma-separated list
    14:4:180         MATLAB-style start:step:end (days)
    180:4:14         descending bounds also accepted (sorted internally)
    180::14          step defaults to 4 days when omitted

Usage:
    python scripts/vary_lookback.py --look-back 14:4:180 --look-ahead 30 \
        --sma-window 20 TSLA
    python scripts/vary_lookback.py --look-back 360:4:90 --look-ahead 90 \
        --saveas tsla_spaghetti.png AAPL MSFT
        python scripts/vary_lookback.py --look-back 4:4:360 --look-ahead 60 --observation-cov 1000 TSLA
        python vary_lookback.py --look-back 4:4:360 --look-ahead 60 --observation-cov 1000 TSLA # Works in Devin cause scripts is cd after fin_kalman


vary_lookback() returns a tidy DataFrame (one row per ticker x lookback x
date) for downstream tabular use; pass show=False or capture the return
value when running experiments at scale.
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Allow `import stock_kalman` when run as a script from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from pykalman import KalmanFilter

import stock_kalman

DEFAULT_LOOKBACK_STEP_DAYS = 4


# ---------------------------------------------------------------------------
# Lookback spec parsing
# ---------------------------------------------------------------------------

def parse_lookback_spec(spec: str) -> list[int]:
    """Parse a lookback argument into a sorted list of day counts.

    Accepts an int, a comma-separated list, or a:b:c colon range where b is
    the step in days (defaults to DEFAULT_LOOKBACK_STEP_DAYS). Bounds may be
    given in either order; endpoints are always included.
    """
    spec = spec.strip()
    if spec.isdigit():
        return [int(spec)]
    if "," in spec:
        vals = sorted({int(float(x)) for x in spec.split(",") if x.strip()})
    elif ":" in spec:
        parts = [p.strip() for p in spec.split(":")]
        if len(parts) != 3:
            raise ValueError(f"bad lookback range '{spec}': expected a:b:c")
        a = int(float(parts[0]))
        step = int(float(parts[1])) if parts[1] else DEFAULT_LOOKBACK_STEP_DAYS
        c = int(float(parts[2]))
        if step <= 0:
            raise ValueError(f"lookback step must be positive, got {step}")
        lo, hi = min(a, c), max(a, c)
        vals = list(range(lo, hi + 1, step))
        if vals[-1] != hi:
            vals.append(hi)  # always honor the stated endpoint
        vals = sorted(set(vals))
    else:
        raise ValueError(
            f"unrecognized lookback spec '{spec}': use an int, a comma list, "
            "or a:b:c range")
    if not vals or min(vals) <= 0:
        raise ValueError("lookback values must be positive")
    return vals


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def fetch_price_history(ticker: str, max_lookback_days: int) -> pd.DataFrame:
    """Fetch daily data covering the largest lookback window (plus buffer)."""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=max_lookback_days + 10)
    print(f"Fetching data for {ticker} from {start_date.date()} "
          f"to {end_date.date()}")
    try:
        stock_data = yf.download(ticker, start=start_date, end=end_date,
                                 progress=False)
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return pd.DataFrame()
    if stock_data is None or stock_data.empty:
        print(f"No data found for ticker {ticker}")
        return pd.DataFrame()
    if isinstance(stock_data.columns, pd.MultiIndex):
        stock_data.columns = stock_data.columns.get_level_values(0)
    return stock_data[~stock_data.index.duplicated(keep="last")].sort_index()


def window_for_lookback(df: pd.DataFrame, lookback_days: int,
                        as_of=None) -> pd.DataFrame:
    """Rows in (as_of - lookback_days, as_of]; as_of defaults to the last
    timestamp in df, so every window ends at 'today'."""
    if as_of is None:
        as_of = df.index[-1]
    cutoff = as_of - pd.Timedelta(days=lookback_days)
    return df.loc[(df.index > cutoff) & (df.index <= as_of)]


# ---------------------------------------------------------------------------
# Core per-lookback computation
# ---------------------------------------------------------------------------

def kalman_filter_forecast(prices: np.ndarray, look_ahead_days: int,
                           transition_cov: float,
                           observation_cov: float) -> tuple:
    """Same 2-state constant-velocity KF as stock_kalman.py, but with
    configurable noise covariances. Returns (kalman_prices, future_prices)."""
    kf = KalmanFilter(
        n_dim_obs=1,
        n_dim_state=2,
        initial_state_mean=[prices[0], 0],
        initial_state_covariance=np.ones((2, 2)),
        transition_matrices=np.array([[1, 1], [0, 1]]),
        observation_matrices=np.array([[1, 0]]),
        transition_covariance=np.eye(2) * transition_cov,
        observation_covariance=np.eye(1) * observation_cov,
    )
    state_means, state_covs = kf.filter(prices.reshape(-1, 1))
    kalman_prices = state_means[:, 0]

    future_states = []
    current_state = state_means[-1]
    current_cov = state_covs[-1]
    for _ in range(look_ahead_days):
        current_state = np.dot(kf.transition_matrices, current_state)
        current_cov = np.dot(np.dot(kf.transition_matrices, current_cov),
                             kf.transition_matrices.T) \
            + kf.transition_covariance
        future_states.append(current_state[0])
    return kalman_prices, np.array(future_states)


def run_lookback(df_window: pd.DataFrame, look_ahead_days: int,
                 sma_window: int, as_of, lookback_days: int,
                 ticker: str, transition_cov: float,
                 observation_cov: float) -> dict:
    """Filter one lookback window ending at `as_of` and forecast forward.

    The Kalman filter only sees prices up to `as_of`, so every prediction
    originates from the same point regardless of lookback length.

    Returns dict with keys: dates_hist, price_hist, kalman_hist,
    future_dates, kalman_future, sma_hist, sma_future, records.
    """
    sma = stock_kalman.calculate_sma(df_window, sma_window)
    kalman_prices, future_predictions = kalman_filter_forecast(
        df_window["Close"].values.astype(float), look_ahead_days,
        transition_cov, observation_cov)
    future_sma = stock_kalman.predict_sma(sma, look_ahead_days)

    future_dates = pd.date_range(start=as_of + timedelta(days=1),
                                 periods=look_ahead_days, freq="B")

    hist_dates = df_window.index
    records = []
    close = df_window["Close"]
    for d, actual, kf in zip(hist_dates, close.values, kalman_prices):
        records.append({"ticker": ticker, "lookback_days": lookback_days,
                        "series": "actual_close", "date": d,
                        "horizon_days": np.nan, "price": float(actual)})
        records.append({"ticker": ticker, "lookback_days": lookback_days,
                        "series": "kalman_filtered", "date": d,
                        "horizon_days": np.nan, "price": float(kf)})
    for i, (d, p) in enumerate(zip(future_dates, future_predictions), start=1):
        records.append({"ticker": ticker, "lookback_days": lookback_days,
                        "series": "kalman_predicted", "date": d,
                        "horizon_days": i, "price": float(p)})

    return {
        "dates_hist": hist_dates,
        "price_hist": close.values.astype(float),
        "kalman_hist": np.asarray(kalman_prices, dtype=float),
        "future_dates": future_dates,
        "kalman_future": np.asarray(future_predictions, dtype=float),
        "sma_hist": sma,
        "sma_future": future_sma,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_spaghetti(ticker: str, results: dict[int, dict],
                   lookbacks: list[int], sma_window: int,
                   look_ahead_days: int, as_of,
                   saveas: str | None = None):
    """Draw the color-coded overlay plot; returns the Figure.

    Each lookback is one color: actual close prices over its window, then
    the Kalman forecast continuing from `as_of` in the same color.
    """
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14, 3.5))
    fig.patch.set_facecolor("black")
    plt.gca().set_facecolor("black")

    cmap = plt.get_cmap("turbo")
    lo, hi = min(lookbacks), max(lookbacks)
    # Color encodes lookback length regardless of draw order.
    lb_to_color = {lb: cmap((lb - lo) / (hi - lo) if hi > lo else 0.5)
                   for lb in lookbacks}

    # SMA from the widest window as a neutral reference (single line).
    widest = results[max(lookbacks)]
    plt.plot(widest["dates_hist"], widest["sma_hist"].values,
             label=f"SMA ({sma_window}d)", color="gray", alpha=0.6, lw=1)
    plt.plot(widest["future_dates"], widest["sma_future"],
             color="gray", alpha=0.6, lw=1, ls="--")

    # Draw longest lookbacks first so shorter ones sit on top and every
    # forecast fan stays visible.
    for lb in sorted(lookbacks, reverse=True):
        r = results[lb]
        c = lb_to_color[lb]
        # Real price over the lookback window; same color continues into
        # the forecast, which always starts at `as_of` (today).
        plt.plot(r["dates_hist"], r["price_hist"], color=c, lw=1.0,
                 alpha=0.9)
        plt.plot(r["future_dates"], r["kalman_future"], color=c, lw=1.0,
                 alpha=0.9, ls="--")

    # Vertical marker: last observed data point / prediction origin.
    plt.axvline(as_of, color="white", lw=1.0, alpha=0.8)
    plt.text(as_of, plt.gca().get_ylim()[1], " today",
             color="white", fontsize=8, va="top")

    # Colorbar legend: lookback days -> color.
    sm = plt.cm.ScalarMappable(cmap=cmap,
                               norm=plt.Normalize(vmin=min(lookbacks),
                                                  vmax=max(lookbacks)))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=plt.gca(), pad=0.01)
    cbar.set_label("Lookback (days)")
    plt.legend(loc="upper left", fontsize=8)

    lb_str = f"{min(lookbacks)}..{max(lookbacks)}" if len(lookbacks) > 1 \
        else str(lookbacks[0])
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.title(f"{ticker} Kalman lookback sweep "
              f"(look-backs: {lb_str} days, look-ahead: {look_ahead_days} days, "
              f"all forecasts from {pd.Timestamp(as_of).date()})")
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()

    if saveas:
        fig.savefig(saveas, dpi=150, facecolor="black")
        print(f"Saved figure to {saveas}")
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def vary_lookback(tickers, lookbacks, look_ahead_days=30, sma_window=20,
                  transition_covariance=0.01, observation_covariance=1.0,
                  saveas=None, show=True, data=None) -> pd.DataFrame:
    """Run the lookback sweep for one or more tickers.

    For every lookback L, the filter is trained on the L calendar days
    ending at the latest data point and predicts `look_ahead_days` trading
    days forward from that same point.

    NOTE on lookback sensitivity: the constant-velocity KF reaches a
    steady-state gain, so the filtered end-state (and hence the forecast)
    only retains memory of roughly the last few weeks of prices. With the
    stock_kalman.py defaults (obs cov 1.0 vs ~$100s prices) lookbacks longer
    than ~6 weeks produce nearly identical predictions. Shorter lookbacks
    and/or larger observation_covariance make the sweep visibly diverge.

    Parameters
    ----------
    tickers : str or list[str]
        Yahoo Finance ticker symbol(s).
    lookbacks : str, int, or list[int]
        Lookback spec (see parse_lookback_spec) or explicit day counts.
    look_ahead_days : int
        Fixed forecast horizon in trading days.
    sma_window : int
        SMA window (trading days) drawn as a neutral reference.
    transition_covariance : float
        Process noise variance scale (stock_kalman.py default: 0.01).
    observation_covariance : float
        Measurement noise variance (stock_kalman.py default: 1.0). Larger
        values slow the filter's adaptation and lengthen its memory, which
        makes predictions more sensitive to lookback length.
    saveas : str, optional
        Path to save the figure; figure is not saved without it.
    show : bool
        Whether to display the plot window.
    data : dict[str, DataFrame], optional
        Pre-fetched OHLCV frames keyed by ticker (avoids refetching when
        sweeping many lookbacks/tickers in batch experiments).

    Returns
    -------
    pd.DataFrame
        Tidy long-format table, one row per (ticker, lookback, date):
          ticker, lookback_days, series, date, horizon_days, price
        where series is 'actual_close', 'kalman_filtered',
        'kalman_predicted', or 'sma'. History rows have horizon_days=NaN;
        predictions are numbered 1..look_ahead_days.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    lb_list = (parse_lookback_spec(lookbacks) if isinstance(lookbacks, str)
               else sorted(set(int(x) for x in lookbacks)))
    if look_ahead_days <= 0:
        raise ValueError("look_ahead_days must be positive")
    if sma_window <= 0:
        raise ValueError("sma_window must be positive")

    all_records = []
    for ticker in tickers:
        if data is not None and ticker in data:
            df = data[ticker]
        else:
            df = fetch_price_history(ticker, max(lb_list))
        if df.empty:
            print(f"Skipping {ticker}: no data")
            continue

        as_of = df.index[-1]  # latest data point = prediction origin
        results = {}
        for lb in lb_list:
            win = window_for_lookback(df, lb, as_of=as_of)
            if len(win) < 10:
                print(f"Skipping {ticker} lookback {lb}d: only "
                      f"{len(win)} rows in window")
                continue
            results[lb] = run_lookback(win, look_ahead_days, sma_window,
                                       as_of, lb, ticker,
                                       transition_covariance,
                                       observation_covariance)
            all_records.extend(results[lb]["records"])

            # SMA reference rows (per-lookback so the tidy table is complete).
            sma = results[lb]["sma_hist"]
            for d, p in zip(results[lb]["dates_hist"], sma.values):
                if pd.notna(p):
                    all_records.append({
                        "ticker": ticker, "lookback_days": lb,
                        "series": "sma", "date": d,
                        "horizon_days": np.nan, "price": float(p)})
            for i, (d, p) in enumerate(
                    zip(results[lb]["future_dates"],
                        results[lb]["sma_future"]), start=1):
                all_records.append({
                    "ticker": ticker, "lookback_days": lb, "series": "sma",
                    "date": d, "horizon_days": i, "price": float(p)})

        used = sorted(results)
        if not used:
            print(f"Skipping {ticker}: no usable lookback windows")
            continue
        if show or saveas:
            fig = plot_spaghetti(ticker, results, used, sma_window,
                                 look_ahead_days, as_of, saveas=saveas)
            if not show:
                plt.close(fig)

    return pd.DataFrame(all_records,
                        columns=["ticker", "lookback_days", "series",
                                 "date", "horizon_days", "price"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kalman filter lookback sweep with spaghetti overlay plot.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--look-back", type=str, default="365",
                        help="Lookback in days: int, comma list, or a:b:c "
                             "range (step defaults to 4 days)")
    parser.add_argument("--look-ahead", type=int, default=30,
                        help="Forecast horizon in trading days")
    parser.add_argument("--sma-window", type=int, default=20,
                        help="SMA window for the reference overlay")
    parser.add_argument("--transition-cov", type=float, default=0.01,
                        help="Kalman process noise variance scale "
                             "(stock_kalman.py default: 0.01)")
    parser.add_argument("--observation-cov", type=float, default=1.0,
                        help="Kalman measurement noise variance "
                             "(stock_kalman.py default: 1.0). Larger values "
                             "make predictions more sensitive to lookback.")
    parser.add_argument("--saveas", type=str, default=None,
                        help="Optional path to save the figure PNG")
    parser.add_argument("tickers", type=str, nargs="+",
                        help="Stock ticker symbol(s), e.g. TSLA AAPL")
    args = parser.parse_args()

    try:
        lb_list = parse_lookback_spec(args.look_back)
    except ValueError as e:
        parser.error(str(e))
    print(f"Lookbacks: {len(lb_list)} windows from "
          f"{lb_list[0]} to {lb_list[-1]} days")

    df = vary_lookback(args.tickers, lb_list,
                       look_ahead_days=args.look_ahead,
                       sma_window=args.sma_window,
                       transition_covariance=args.transition_cov,
                       observation_covariance=args.observation_cov,
                       saveas=args.saveas, show=True)
    if not df.empty:
        print(f"\nReturned {len(df)} rows for "
              f"{df['ticker'].nunique()} ticker(s)")
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
