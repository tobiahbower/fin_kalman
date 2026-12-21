"""Stage 3: portfolio construction for three investors.

Uses the validated Kalman forecasts (primary horizon) plus historical return
covariance to build five allocation strategies per investor:
  1. equal_weight      - 1/N per company
  2. performance       - weight proportional to forecast return (floored at 0)
  3. risk_adjusted     - forecast return / historical volatility
  4. min_volatility    - minimum-variance portfolio (SLSQP, long-only)
  5. diversified       - capped inverse-volatility across companies/sectors

All forecasts are model predictions, NOT guaranteed returns; outputs label
them as such.
"""
import logging
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import config
import experiments as exp

log = logging.getLogger("portfolio")

STRATEGIES = ["equal_weight", "performance", "risk_adjusted",
              "min_volatility", "diversified"]


def load_forecasts() -> pd.DataFrame:
    """One row per ticker with current price and per-horizon predicted prices."""
    rows = []
    for t in _selected():
        rows.append(exp.live_forecast(t, _cfg_params(t), _chosen_lookback(t)))
    return pd.DataFrame(rows).set_index("ticker")


def _selected() -> list[str]:
    path = os.path.join(config.BASE_DIR, config.DIRS["processed"],
                        "selected_tickers.csv")
    return pd.read_csv(path)["ticker"].tolist()


def _chosen() -> dict:
    path = os.path.join(config.BASE_DIR, config.DIRS["comparisons"],
                        "chosen_configs.csv")
    df = pd.read_csv(path).set_index("ticker")
    return df.to_dict("index")


def _cfg_params(ticker: str) -> pd.Series:
    """Chosen config's noise parameters, stored in chosen_configs.csv."""
    c = _chosen()[ticker]
    return pd.Series({
        "q_price": c["q_price"], "q_vel": c["q_vel"],
        "r": c["r"], "p0": c["p0"],
    })


def _chosen_lookback(ticker: str) -> int:
    return int(_chosen()[ticker]["lookback"])


def return_covariance(tickers: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    """Daily-return covariance over the trailing window + annualized vols."""
    rets = {}
    for t in tickers:
        close = exp.load_prices(t)
        rets[t] = close.pct_change().tail(config.VOL_LOOKBACK_DAYS)
    R = pd.DataFrame(rets).dropna(how="all")
    cov = R.cov() * 252  # annualized
    vol = np.sqrt(np.diag(cov.values))
    return pd.DataFrame(cov, index=tickers, columns=tickers), pd.Series(vol, index=tickers)


def _normalize(w: np.ndarray) -> np.ndarray:
    w = np.clip(np.asarray(w, dtype=float), 0, None)
    s = w.sum()
    return w / s if s > 0 else np.full(len(w), 1 / len(w))


def weights_for(strategy: str, tickers: list[str], pred_ret: pd.Series,
                vols: pd.Series, cov: pd.DataFrame,
                sectors: pd.Series | None = None) -> np.ndarray:
    n = len(tickers)
    if strategy == "equal_weight":
        return np.full(n, 1 / n)
    if strategy == "performance":
        return _normalize(pred_ret.clip(lower=0).values)
    if strategy == "risk_adjusted":
        score = (pred_ret.clip(lower=0) / vols.replace(0, np.nan)).fillna(0)
        return _normalize(score.values)
    if strategy == "min_volatility":
        S = cov.loc[tickers, tickers].values
        w0 = np.full(n, 1 / n)
        res = minimize(lambda w: w @ S @ w, w0, method="SLSQP",
                       bounds=[(0, 1)] * n,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                       options={"maxiter": 500, "ftol": 1e-12})
        if not res.success:
            log.warning("min-vol optimization failed: %s", res.message)
            return w0
        return np.clip(res.x, 0, 1) / res.x.sum()
    if strategy == "diversified":
        # Capped inverse-volatility; caps enforce spread across names and,
        # indirectly, industries since sector membership is in the metadata.
        inv = 1.0 / vols.replace(0, np.nan)
        w = _normalize(inv.fillna(inv.median()).values)
        cap = config.MAX_WEIGHT_PER_STOCK
        for _ in range(50):
            excess_mask = w > cap
            if not excess_mask.any():
                break
            excess = (w[excess_mask] - cap).sum()
            w[excess_mask] = cap
            free = ~excess_mask
            if not free.any() or w[free].sum() <= 0:
                break
            w[free] += excess * w[free] / w[free].sum()
        return w / w.sum()
    raise ValueError(strategy)


def build_portfolios(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (detail_df, summary_df)."""
    tickers = list(forecasts.index)
    cov, vols = return_covariance(tickers)
    sectors = _sector_map(tickers)

    hname = next(name for name, days in config.HORIZONS.items()
                 if days == config.PORTFOLIO_HORIZON)
    pred_col = f"{hname}_predicted_price"
    ret_col = f"{hname}_predicted_return"

    current = forecasts["current_price"]
    # Linear KF extrapolation can go negative at long horizons; clip at zero
    # for valuation (documented limitation, see documentation/).
    pred_price = forecasts[pred_col].clip(lower=0.0)
    pred_ret = (pred_price / current - 1.0)

    detail_rows, summary_rows = [], []
    for investor, capital in config.INVESTORS.items():
        for strat in STRATEGIES:
            w = weights_for(strat, tickers, pred_ret, vols, cov, sectors)
            alloc = w * capital
            shares = alloc / current.values
            port_value = float(np.sum(shares * pred_price.values))
            port_annual_vol = float(np.sqrt(w @ cov.values @ w))
            # cov is annualized; scale to the forecast horizon (trading days)
            port_horizon_vol = port_annual_vol * np.sqrt(
                config.PORTFOLIO_HORIZON / 252.0)
            exp_ret = port_value - capital
            for t, wi in zip(tickers, w):
                detail_rows.append({
                    "investor": investor, "capital": capital,
                    "strategy": strat, "ticker": t,
                    "sector": sectors.get(t, ""),
                    "weight": wi,
                    "allocation_usd": wi * capital,
                    "current_price": current[t],
                    "forecast_price": pred_price[t],
                    "forecast_return": pred_ret[t],
                    "est_shares": shares[tickers.index(t)],
                    "historical_vol_annual": vols[t],
                })
            summary_rows.append({
                "investor": investor, "capital": capital, "strategy": strat,
                "forecasted_portfolio_value": port_value,
                "expected_dollar_return": exp_ret,
                "expected_roi_pct": exp_ret / capital * 100.0,
                "portfolio_vol_annual": port_annual_vol,
                "portfolio_vol_horizon": port_horizon_vol,
                "max_weight": float(w.max()),
                "n_positions": int((w > 1e-9).sum()),
                "note": "Forecasts are model predictions, not guaranteed returns.",
            })
            log.info("%s $%s %s -> value $%.2f (%.2f%%)",
                     investor, capital, strat, port_value,
                     exp_ret / capital * 100)

    detail = pd.DataFrame(detail_rows)
    summary = pd.DataFrame(summary_rows)
    return detail, summary


def _sector_map(tickers: list[str]) -> dict:
    path = os.path.join(config.BASE_DIR, config.DIRS["processed"],
                        "candidate_metrics.csv")
    if not os.path.exists(path):
        return {}
    m = pd.read_csv(path, index_col=0)
    return {t: (m.loc[t, "sector"] if t in m.index else "") for t in tickers}


def save(forecasts: pd.DataFrame) -> None:
    detail, summary = build_portfolios(forecasts)
    out = config.BASE_DIR
    for investor, capital in config.INVESTORS.items():
        fn = f"investor_{int(capital)}.csv"
        d = detail[detail.investor == investor]
        d.to_csv(os.path.join(out, config.DIRS["portfolio"], fn), index=False)
    summary.to_csv(os.path.join(out, config.DIRS["portfolio"],
                                "portfolio_comparison.csv"), index=False)
    # Also a compact forecast table used by the report.
    fc = forecasts.reset_index()
    fc.to_csv(os.path.join(out, config.DIRS["reports"],
                           "stock_forecast_summary.csv"), index=False)
    log.info("portfolio outputs written")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    save(load_forecasts())
