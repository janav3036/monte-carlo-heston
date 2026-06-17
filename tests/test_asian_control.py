import numpy as np
from scipy.stats import norm
from models.gbm import simulate_gbm
from payoffs.asian import geometric_asian_call
def geo_asian_call_analytical(S0, K, r, sigma, T):
    s = sigma * np.sqrt(T / 3)
    m = np.log(S0) + (r - 0.5 * sigma**2) * T / 2
    d1 = (m + s**2 - np.log(K)) / s
    d2 = d1 - s
    return np.exp(-r * T) * (np.exp(m + 0.5 * s**2) * norm.cdf(d1) - K * norm.cdf(d2))

def test_geometric_asian_vs_analytical():
    S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
    N_paths, N_steps = 50_000, 252

    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=42)
    mc_price, _ = geometric_asian_call(paths, K, r, T)
    analytical = geo_asian_call_analytical(S0, K, r, sigma, T)

    rel_err = abs(mc_price - analytical) / analytical
    assert rel_err < 0.005, \
        f"Geometric Asian error too large: MC={mc_price:.4f}, analytical={analytical:.4f}, err={rel_err:.4%}"
