"""Central configuration for the stock prediction experiment.

All randomness is seeded so the experiment is reproducible.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# ~4 years of daily data gives enough room for a 252-day lookback, 8
# backtest origins, and a 252-trading-day forecast horizon.
DATA_YEARS = 4
DATA_INTERVAL = "1d"

# Candidate universe screened for selection (liquid, large-cap names).
CANDIDATE_TICKERS = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "AVGO", "TSLA", "AMD", "NFLX",
    "JPM", "V", "UNH", "COST", "XOM", "LLY", "WMT", "ORCL", "CRM", "ADBE",
]
N_STOCKS = 10

# ---------------------------------------------------------------------------
# Kalman filter experiments
# ---------------------------------------------------------------------------
N_SIMULATIONS = 5000          # parameter configurations per stock
BASE_LOOKBACK_DAYS = 180      # trading days (baseline per spec)
LOOKBACK_CHOICES = [126, 180, 252]   # trading days

# Forecast horizons in TRADING days, mapped from the spec's calendar-day table.
HORIZONS = {
    "14d_calendar": 10,
    "28d_calendar": 20,
    "180d_calendar": 126,
    "365d_calendar": 252,
}
PRIMARY_HORIZON = 126  # ~6 months, used for portfolio expected values

N_BACKTEST_ORIGINS = 8      # walk-forward evaluation origins per stock
TUNE_FRACTION = 0.6         # first 60% of origins -> tuning, rest -> validation
SEED = 20261221

# Noise parameter sampling ranges (log-uniform), applied to prices
# normalized by the window mean (price / mean * 100).
Q_PRICE_RANGE = (1e-3, 1e2)    # process noise variance, price component
Q_VEL_RANGE = (1e-5, 1e1)      # process noise variance, velocity component
R_RANGE = (1e-2, 1e4)          # measurement noise variance
P0_RANGE = (1e-2, 1e3)         # initial state covariance scale

# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------
INVESTORS = {"A": 200.0, "B": 1000.0, "C": 5000.0}
PORTFOLIO_HORIZON = PRIMARY_HORIZON
MAX_WEIGHT_PER_STOCK = 0.25   # concentration cap used by 'diversified' strategy
VOL_LOOKBACK_DAYS = 252       # trailing window for return covariance

# ---------------------------------------------------------------------------
# Output folders (relative to BASE_DIR)
# ---------------------------------------------------------------------------
DIRS = {
    "raw": "data/raw",
    "processed": "data/processed",
    "sim_results": "experiments/simulation_results",
    "comparisons": "experiments/model_comparisons",
    "portfolio": "portfolio_analysis",
    "reports": "reports",
    "docs": "documentation",
    "charts": "reports/charts",
}

for _d in DIRS.values():
    os.makedirs(os.path.join(BASE_DIR, _d), exist_ok=True)
