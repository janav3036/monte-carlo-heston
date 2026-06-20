import numpy as np
from scipy.stats import norm
from models.gbm import simulate_gbm
from payoffs.asian import arithmetic_asian_call, geometric_asian_call

def geo_asian_call_analytical(S0, K, r, sigma, T):
    s = sigma * np.sqrt(T / 3)
    m = np.log(S0) + (r - 0.5 * sigma**2) * T / 2
    d1 = (m + s**2 - np.log(K)) / s
    d2 = d1 - s
    return np.exp(-r * T) * (np.exp(m + 0.5 * s**2) * norm.cdf(d1) - K * norm.cdf(d2))

def asian_cv_price(S0, K, r, sigma, T, N_paths, N_steps,
                   pilot_paths=5000, seed=None):
    rng = np.random.default_rng(seed)

    pilot = simulate_gbm(S0, r, sigma, T, pilot_paths, N_steps,
                         seed=rng.integers(1e9))
    disc = np.exp(-r * T)
    arith_pilot = disc * np.maximum(pilot[:, 1:].mean(axis=1) - K, 0)
    geo_pilot = disc * np.maximum(np.exp(np.log(pilot[:, 1:]).mean(axis=1)) - K, 0)

    cov_mat = np.cov(arith_pilot, geo_pilot)
    beta = cov_mat[0, 1] / cov_mat[1, 1]

    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps,
                         seed=rng.integers(1e9))
    arith_payoffs = disc * np.maximum(paths[:, 1:].mean(axis=1) - K, 0)
    geo_payoffs = disc * np.maximum(np.exp(np.log(paths[:, 1:]).mean(axis=1)) - K, 0)

    analytical = geo_asian_call_analytical(S0, K, r, sigma, T)
    cv_payoffs = arith_payoffs - beta * (geo_payoffs - analytical)

    price = cv_payoffs.mean()
    se = cv_payoffs.std(ddof=1) / np.sqrt(N_paths)
    return price, se


