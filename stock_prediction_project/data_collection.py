"""Stage 1: download data and select the 10 companies.

Fetches ~4 years of daily OHLCV data plus key statistics for the candidate
universe, computes selection metrics, picks 10 companies spanning sectors,
and writes raw + processed CSVs.
"""
import logging
import os
import time

import numpy as np
import pandas as pd
import yfinance as yf

import config

log = logging.getLogger("data")


def fetch_history(ticker: str) -> pd.DataFrame:
    """Download daily OHLCV for one ticker. Returns empty DF on failure."""
    end = pd.Timestamp.today().normalize()
    start = end - pd.DateOffset(years=config.DATA_YEARS + 1)  # buffer for holidays
    try:
        df = yf.download(
            ticker, start=start, end=end, interval=config.DATA_INTERVAL,
            progress=False, auto_adjust=False, threads=False,
        )
    except Exception as exc:  # noqa: BLE001 - log and continue
        log.warning("download failed for %s: %s", ticker, exc)
        return pd.DataFrame()
    if df is None or df.empty:
        log.warning("no data returned for %s", ticker)
        return pd.DataFrame()
    # yfinance may return multi-index columns; flatten to single level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


def compute_metrics(df: pd.DataFrame) -> dict:
    """Selection metrics from a raw OHLCV frame."""
    close = df["Close"].astype(float)
    if len(close) < 200:
        return {}
    rets = close.pct_change().dropna()
    last = float(close.iloc[-1])
    year_ago = close.asof(close.index[-1] - pd.DateOffset(days=365))
    ret_1y = last / float(year_ago) - 1 if pd.notna(year_ago) else np.nan
    ret_6m = last / float(close.asof(close.index[-1] - pd.DateOffset(days=182))) - 1 \
        if pd.notna(close.asof(close.index[-1] - pd.DateOffset(days=182))) else np.nan
    vol = float(rets.tail(252).std() * np.sqrt(252)) if len(rets) >= 60 else np.nan
    dollar_vol = float((df["Close"] * df["Volume"]).tail(60).mean())
    mcap = np.nan
    try:
        info = yf.Ticker(df.attrs.get("ticker", "")).info or {}
        mcap = info.get("marketCap", np.nan)
    except Exception:  # noqa: BLE001
        pass
    sector = ""
    try:
        sector = (yf.Ticker(df.attrs.get("ticker", "")).info or {}).get("sector", "") or ""
    except Exception:  # noqa: BLE001
        pass
    return {
        "last_price": last,
        "return_6m": ret_6m,
        "return_1y": ret_1y,
        "volatility_1y": vol,
        "avg_dollar_volume": dollar_vol,
        "market_cap": mcap,
        "sector": sector,
        "n_obs": len(close),
    }


def select_stocks(metrics: pd.DataFrame) -> list[str]:
    """Pick N_STOCKS names: liquid large-caps with strong risk-adjusted momentum,
    while keeping sector diversity for the 'diversified' portfolio strategy."""
    df = metrics.dropna(subset=["return_1y", "volatility_1y", "avg_dollar_volume"]).copy()
    # Liquidity + size screen.
    df = df[(df["avg_dollar_volume"] > 5e8) & (df["market_cap"] > 5e10)]
    if len(df) < config.N_STOCKS:
        df = metrics.dropna(subset=["return_1y"]).copy()
    # Composite score: momentum rewarded, volatility penalized, liquidity rewarded.
    df["score"] = (
        0.5 * df["return_1y"].rank(pct=True)
        + 0.3 * (1 - df["volatility_1y"].rank(pct=True))
        + 0.2 * df["avg_dollar_volume"].rank(pct=True)
    )
    df = df.sort_values("score", ascending=False)

    selected: list[str] = []
    sector_count: dict[str, int] = {}
    max_per_sector = 4  # keep the book diversified across industries
    for _, row in df.iterrows():
        sec = row["sector"] or "Unknown"
        if sector_count.get(sec, 0) >= max_per_sector:
            continue
        selected.append(row.name)
        sector_count[sec] = sector_count.get(sec, 0) + 1
        if len(selected) == config.N_STOCKS:
            break
    # Backfill if sector cap left us short.
    for ticker in df.index:
        if len(selected) == config.N_STOCKS:
            break
        if ticker not in selected:
            selected.append(ticker)
    return selected[: config.N_STOCKS]


def add_processed_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Derived columns: returns, volatility, common technical indicators."""
    out = df.copy()
    close = out["Close"].astype(float)
    out["daily_return"] = close.pct_change()
    out["log_return"] = np.log(close).diff()
    out["volatility_20d"] = out["daily_return"].rolling(20).std() * np.sqrt(252)
    out["sma_20"] = close.rolling(20).mean()
    out["sma_50"] = close.rolling(50).mean()
    out["ema_12"] = close.ewm(span=12, adjust=False).mean()
    out["ema_26"] = close.ewm(span=26, adjust=False).mean()
    out["macd"] = out["ema_12"] - out["ema_26"]
    out["rsi_14"] = _rsi(close, 14)
    out["obv"] = _obv(out)
    return out


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _obv(df: pd.DataFrame) -> pd.Series:
    close = df["Close"].astype(float)
    direction = np.sign(close.diff()).fillna(0)
    return (direction * df["Volume"].astype(float)).cumsum()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    rows = []
    frames = {}
    for i, ticker in enumerate(config.CANDIDATE_TICKERS):
        log.info("[%d/%d] fetching %s", i + 1, len(config.CANDIDATE_TICKERS), ticker)
        df = fetch_history(ticker)
        if df.empty:
            continue
        df.attrs["ticker"] = ticker
        frames[ticker] = df
        m = compute_metrics(df)
        m["ticker"] = ticker
        rows.append(m)
        time.sleep(0.5)  # be polite to the API

    metrics = pd.DataFrame(rows).set_index("ticker")
    metrics.to_csv(os.path.join(config.BASE_DIR, config.DIRS["processed"],
                                "candidate_metrics.csv"), index=True)
    log.info("candidate metrics for %d tickers", len(metrics))

    selected = select_stocks(metrics)
    log.info("selected: %s", ", ".join(selected))
    pd.Series(selected, name="ticker").to_csv(
        os.path.join(config.BASE_DIR, config.DIRS["processed"], "selected_tickers.csv"),
        index=False)

    # Persist raw + processed data for the selected names.
    for ticker in selected:
        df = frames[ticker]
        raw_path = os.path.join(config.BASE_DIR, config.DIRS["raw"], f"{ticker}_raw.csv")
        df.to_csv(raw_path)
        proc = add_processed_columns(df)
        proc_path = os.path.join(config.BASE_DIR, config.DIRS["processed"],
                                 f"{ticker}_processed.csv")
        proc.to_csv(proc_path)
        log.info("saved %s (%d rows)", ticker, len(df))

    print(metrics.loc[selected].to_string())


if __name__ == "__main__":
    main()
