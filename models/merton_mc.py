from scipy.stats import norm
import numpy as np

def _bs_call(S0, K, r, sigma, T):
    if sigma <= 0 or T <= 0:
        return max(S0 - K * np.exp(-r * T), 0.0)
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def merton_european_call_analytical(S0, K, r, sigma, T, lam, mu_J, sigma_J, N_terms = 50):
    from math import factorial, exp

    lam_prime = lam * np.exp(mu_J + 0.5 * sigma_J**2)

    price = 0.0
    for n in range(N_terms):
        poisson_weight = np.exp(-lam_prime * T) * (lam_prime * T)**n / factorial(n)
        r_n = r - lam * (np.exp(mu_J + 0.5 * sigma_J**2) - 1) + n * (mu_J + 0.5 * sigma_J**2) / T
        sigma_n = np.sqrt(sigma**2 + n * sigma_J**2 / T)
        price += poisson_weight * _bs_call(S0, K, r_n, sigma_n, T)

    return price

def simulate_merton(S0, r, sigma, T, lam, mu_J, sigma_J,
                    N_paths, N_steps, seed = None):
    rng = np.random.default_rng(seed)
    dt = T / N_steps

    jump_comp = lam * (np.exp(mu_J + 0.5*sigma_J**2) - 1)

    log_S = np.zeros((N_paths, N_steps + 1))
    log_S[:, 0] = np.log(S0)

    for t in range(N_steps):
        Z = rng.standard_normal(N_paths)
        diff = (r - 0.5 * sigma**2 - jump_comp) * dt + sigma * np.sqrt(dt) * Z

        n_jumps = rng.poisson(lam * dt, size=N_paths)

        jump_sizes = np.zeros(N_paths)
        for i in range(N_paths):
            if n_jumps[i] > 0:
                jump_sizes[i] = np.sum(
                    mu_J + sigma_J * rng.standard_normal(n_jumps[i])
                )

        log_S[:, t+1] = log_S[:, t] + diff + jump_sizes

    return np.exp(log_S)