# Stock Prediction & Portfolio Analysis — Final Report

**Date:** December 21, 2026 · **Data through:** December 18, 2026 (last trading day)
**Method:** Kalman filter forecasting · 50,000 simulations · walk-forward validation

> **Important:** Everything in this report is a *model output*, not financial advice.
> Forecasted returns are hypothetical. Past model performance does not guarantee
> future results. See `documentation/assumptions_and_limitations.md`.

---

## 1. The 10 companies

Selected from a 20-name universe of large, liquid companies by composite score
(momentum + low volatility + liquidity), capped at 4 per sector for
diversification. Full metrics: `reports/stock_selection.csv`.

| Ticker | Company | Sector | Price | 1Y Return | Vol (ann.) | ~$M daily $vol |
|---|---|---|---|---|---|---|
| AAPL | Apple | Technology | $337.76 | +24.1% | 25% | 15,471 |
| V | Visa | Financials | $428.21 | +23.8% | 23% | 2,750 |
| COST | Costco | Cons. Defensive | $1,041.02 | +21.4% | 20% | 2,527 |
| XOM | ExxonMobil | Energy | $154.31 | +32.4% | 28% | 2,287 |
| LLY | Eli Lilly | Healthcare | $1,315.00 | +24.4% | 35% | 3,810 |
| AMD | Advanced Micro Devices | Technology | $512.84 | +155.1% | 78% | 15,290 |
| AMZN | Amazon | Cons. Cyclical | $264.38 | +16.6% | 35% | 11,255 |
| WMT | Walmart | Cons. Defensive | $121.78 | +6.1% | 26% | 2,808 |
| META | Meta Platforms | Comm. Services | $712.46 | +7.2% | 44% | 12,533 |
| JPM | JPMorgan Chase | Financials | $304.23 | −2.8% | 23% | 2,525 |

## 2. What the model predicts (live forecasts)

Each stock was run through its *validated best* configuration (chosen on
tuning data, confirmed on held-out data). Prices are the Kalman filter's
constant-velocity extrapolation — see limitations before trusting the long end.

| Ticker | Now | +10d | +20d | +126d (~6mo) | +252d (~1yr) |
|---|---|---|---|---|---|
| AAPL | 337.76 | 337.60 | 337.92 | 341.37 (+1.1%) | 345.47 (+2.3%) |
| V | 428.21 | 430.85 | 433.99 | 467.21 (+9.1%) | 506.70 (+18.3%) |
| COST | 1,041.02 | 1,059.53 | 1,063.43 | 1,104.76 (+6.1%) | 1,153.89 (+10.8%) |
| XOM | 154.31 | 153.15 | 152.70 | 147.90 (−4.2%) | 142.20 (−7.8%) |
| LLY | 1,315.00 | 1,323.06 | 1,331.10 | 1,416.32 (+7.7%) | 1,517.62 (+15.4%) |
| AMD | 512.84 | 402.97 | 378.29 | 116.67 (−77.3%) | −194.32* |
| AMZN | 264.38 | 258.74 | 260.49 | 278.97 (+5.5%) | 300.94 (+13.8%) |
| WMT | 121.78 | 125.89 | 126.84 | 136.95 (+12.5%) | 148.97 (+22.3%) |
| META | 712.46 | 682.32 | 703.84 | 931.96 (+30.8%) | 1,203.12 (+68.9%) |
| JPM | 304.23 | 310.24 | 309.70 | 303.93 (−0.1%) | 297.07 (−2.4%) |

\* Negative price = linear-model artifact (documented limitation). Treat AMD's
long-horizon numbers as "model breakdown," not a real forecast.

## 3. How good are the predictions? (the honest part)

5,000 parameter configurations per stock were backtested over 8 historical
origins (5 tuning / 3 held-out validation). Headline: **the Kalman filter is
only modestly useful — it beats naive baselines on some names and loses on
others.**

Validation MAPE (lower = better) and directional accuracy at the ~6-month
horizon, vs. "price stays the same" (persistence) and SMA-20 baselines:

| Ticker | KF MAPE | KF dir-acc | Best baseline MAPE | Verdict |
|---|---|---|---|---|
| AAPL | 8.5% | 67% | 9.1% (persist) | KF slightly better |
| V | 12.1% | **0%** | 3.7% (SMA20) | KF much worse |
| COST | 7.5% | 67% | 3.0% (SMA20) | KF worse on RMSE |
| XOM | 8.0% | 100% | 10.3% (SMA20) | KF better |
| LLY | 21.1% | 100% | 17.1% (SMA20) | Mixed |
| AMD | 63.8% | 33% | 44.5% (persist) | KF much worse |
| AMZN | 15.5% | 33% | 4.6% (SMA20) | KF worse |
| WMT | 15.4% | 67% | 7.7% (persist) | KF worse |
| META | 42.9% | 33% | 12.0% (persist) | KF much worse |
| JPM | 0.6% | 100% | 5.5% (persist) | KF better* |

\* Only 3 validation origins — a perfect score there is partly luck. Short
horizons (10–20 days) are more accurate everywhere (MAPE 2–11%); errors grow
sharply at 126–252 days, as expected for trend extrapolation.

**Bottom line:** the model is best at short-horizon tracking and at trending,
lower-volatility names (AAPL, XOM, JPM, COST). It fails on high-volatility,
news-driven names (AMD, META, AMZN, V) where momentum reverses.

## 4. Portfolio recommendations

Expected values use the 126-trading-day (~6-month) forecasts; fractional
shares assumed. **ROI figures are model outputs, not promises.**

| Strategy | $200 → est. value | $1,000 → est. value | $5,000 → est. value | Ann. vol | Max single weight |
|---|---|---|---|---|---|
| Equal weight | $198 (−0.9%) | $991 (−0.9%) | $4,956 (−0.9%) | 14.6% | 10% |
| Performance-weighted | $236 (+18.1%) | $1,181 (+18.1%) | $5,904 (+18.1%) | 21.7% | **42%** |
| Risk-adjusted | $231 (+15.5%) | $1,155 (+15.5%) | $5,777 (+15.5%) | 18.2% | 31% |
| Minimum volatility | $203 (+1.4%) | $1,014 (+1.4%) | $5,068 (+1.4%) | **11.6%** | 23% |
| Diversified (capped) | $207 (+3.4%) | $1,034 (+3.4%) | $5,170 (+3.4%) | 12.5% | 14% |

### Guidance by investor

- **Investor A ($200):** the *diversified* or *minimum-volatility* book. The
  performance-weighted book concentrates ~42% in one name — too risky for a
  small account where a single bad forecast dominates. If you want the model's
  upside, cap any single position at ~15–20% manually.
- **Investor B ($1,000):** *risk-adjusted* offers the best return-per-unit-risk
  in this experiment (+15.5% expected at 18% vol), but given the model's mixed
  validation record, *diversified* (+3.4% at 12.5% vol) is the more defensible
  choice. Consider a blend.
- **Investor C ($5,000):** same weights scale linearly with fractional shares.
  The *minimum-volatility* book best matches capital preservation goals; the
  *performance* book maximizes modeled upside but with real concentration and
  model risk.

**Caveat on the +18% figure:** it is driven largely by the model's bullish
META (+31%) and WMT (+12%) forecasts — two of the names where validation was
weakest. Do not treat it as an expected return.

## 5. Qualitative market context (Dec 2026)

- **Macro:** The Fed *hiked* to 4.00–4.25% in December (Chair Warsh) and
  signaled ~2 more hikes in 2027; CPI ~3.7% YoY; S&P 500 ~6% off its October
  high with poor breadth; mortgage rates >7%. A hawkish, late-cycle tape is a
  headwind for long-duration/tech forecasts.
- **Semis correction:** SOX is ~40% below its June peak; BofA sees 10–15% more
  downside with a possible Q1-2027 trough; NVDA trades ~8x forward earnings.
  AMD's +155% run makes it the most fragile forecast in the book.
- **Bright spots:** LLY's incretin franchise (Q3 rev +39%, retatrutide beat
  Zepbound head-to-head, EU/US Foundayo approvals) is the strongest fundamental
  story; V's duopoly + AI-agent payments optionality; COST/WMT winning grocery
  share from inflation-weary shoppers; META's Muse agent engagement surging
  (RBC/JPMorgan 2027 picks) though FCF is negative.
- **Connection to model:** qualitative momentum broadly agrees with the
  model's *direction* on LLY, COST, WMT, V — but the model's *magnitudes*
  (META +31%, WMT +22% at 1yr) exceed what fundamentals support. Where
  qualitative and quantitative disagree (AMD bearish model vs Buy analysts;
  V bullish model vs 0% validation accuracy), trust neither blindly — reduce
  position size instead.

Per-ticker detail with sources: `reports/qualitative_market_analysis.csv`.

## 6. Limitations & future improvements

1. **The model is a trend-follower, not a forecaster of fundamentals.** It
   knows nothing about earnings, rates, or news. Long-horizon numbers are
   linear extrapolation.
2. **It can predict impossible prices** (AMD 365d < $0). Next iteration:
   filter log-prices or returns, or add a mean-reversion term.
3. **Validation is thin** (3 held-out origins). A proper walk-forward with
   monthly origins over 5+ years would be more convincing.
4. **Baselines win often.** A "no-change" forecast beat the Kalman filter on
   7 of 10 names at 126 days. Any future work should prove incremental value
   over naive baselines before claiming predictive power.
5. **Next steps worth testing:** returns-space KF, regime-switching noise,
   ensembling across top-K configs instead of one winner, and incorporating
   the qualitative signals above as features.

## Reproduce

```
cd stock_prediction_project
python -m venv ../.venv && ../.venv/Scripts/pip install -r ../requirements.txt scipy
../.venv/Scripts/python run_all.py all
```

All outputs are CSV/PNG/Markdown under `stock_prediction_project/`; see
`documentation/experiment_configuration.md` for every parameter and seed.
