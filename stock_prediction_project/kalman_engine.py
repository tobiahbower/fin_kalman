"""Batched Kalman filter engine.

Replicates the model in stock_kalman.py exactly:
  - 2-state constant-velocity model: state = [price, velocity]
  - F = [[1, 1], [0, 1]],  H = [1, 0]
  - initial state = [first_obs, 0]
  - standard (linear) Kalman filter -- NOT EKF/UKF

The only difference is that filtering is vectorized across many parameter
configurations at once, and observations are normalized to the window mean
(y = 100 * price / mean) so noise parameters are comparable across stocks
at different price levels. Forecasts are mapped back to dollars.
"""
import numpy as np

F = np.array([[1.0, 1.0], [0.0, 1.0]])
H = np.array([1.0, 0.0])


def sample_configs(n: int, rng: np.random.Generator) -> dict:
    """Sample n random filter configurations (log-uniform noise params)."""
    lookbacks = rng.choice(
        np.array([126, 180, 252]), size=n,
        p=[1 / 3, 1 / 3, 1 / 3],
    ).astype(int)
    return {
        "config_id": np.arange(n),
        "lookback": lookbacks,
        "q_price": np.exp(rng.uniform(*np.log([1e-3, 1e2]), size=n)),
        "q_vel": np.exp(rng.uniform(*np.log([1e-5, 1e1]), size=n)),
        "r": np.exp(rng.uniform(*np.log([1e-2, 1e4]), size=n)),
        "p0": np.exp(rng.uniform(*np.log([1e-2, 1e3]), size=n)),
    }


def configs_to_arrays(cfg: dict, idx: np.ndarray) -> tuple:
    """Extract per-config parameter arrays for a subset of configs."""
    Q = np.zeros((len(idx), 2, 2))
    Q[:, 0, 0] = cfg["q_price"][idx]
    Q[:, 1, 1] = cfg["q_vel"][idx]
    R = cfg["r"][idx].astype(float)
    P0 = cfg["p0"][idx].astype(float)
    return Q, R, P0


def normalize_window(prices: np.ndarray) -> tuple[np.ndarray, float]:
    """y = 100 * price / window_mean. Returns (normalized, scale_factor)."""
    mean = float(np.mean(prices))
    scale = mean / 100.0  # multiply normalized values by this -> dollars
    return prices / scale, scale


def denormalize(values: np.ndarray, scale: float) -> np.ndarray:
    return values * scale


def batched_filter(obs: np.ndarray, Q: np.ndarray, R: np.ndarray,
                   p0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run the constant-velocity KF for many configs over one observation series.

    obs : (T,) shared observation sequence (already normalized).
    Q   : (N,2,2) process noise covariance per config
    R   : (N,)   measurement noise variance per config
    p0  : (N,)   initial state covariance scale (P0 = p0 * I2)

    Returns final filtered (mean (N,2), cov (N,2,2)).
    """
    n = Q.shape[0]
    m = np.empty((n, 2))
    m[:, 0] = obs[0]
    m[:, 1] = 0.0
    P = np.zeros((n, 2, 2))
    P[:, 0, 0] = p0
    P[:, 1, 1] = p0

    Ft = F.T
    for y in obs[1:]:
        # Predict
        m = m @ Ft
        P = np.einsum("ij,njk,lk->nil", F, P, F) + Q
        # Update
        v = y - m[:, 0]
        S = P[:, 0, 0] + R
        K = P[:, :, 0] / S[:, None]              # (N,2) gain
        m = m + K * v[:, None]
        P = P - np.einsum("ni,nj->nij", K, P[:, 0, :])
        # Keep covariance symmetric / PSD-safe
        P = 0.5 * (P + P.transpose(0, 2, 1))
    return m, P


def forecast_prices(m: np.ndarray, horizons: list[int]) -> np.ndarray:
    """Forecast observation (price component) h steps ahead.

    F^h = [[1, h], [0, 1]]  =>  predicted price = m0 + h * m1.
    Returns array (N, len(horizons)) in the same units as the filter input.
    """
    h = np.asarray(horizons, dtype=float)
    return m[:, [0]] + m[:, [1]] * h[None, :]
