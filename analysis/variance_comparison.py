import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gbm import simulate_gbm
from payoffs.asian import arithmetic_asian_call
from variance_reduction.quasi_mc import get_sobol_normals 
from variance_reduction.stratified import get_stratified_normals
from variance_reduction.control_variates import asian_cv_price


S0, K, r, sigma, T = 100, 100, 0.05, 0.3, 1.0
N_steps = 252
N = 10000

paths = simulate_gbm(S0, r, sigma, T, N, N_steps, seed=0)
price_naive, se_naive = arithmetic_asian_call(paths, K, r, T)

dt = T / N_steps
rng = np.random.default_rng(0)
Z =rng.standard_normal((N, N_steps))
drift = (r - 0.5 * sigma**2) * dt
diffusion = sigma * np.sqrt(dt)
log_S_normal = np.cumsum(drift + diffusion * Z, axis=1)
log_S_anti = np.cumsum(drift + diffusion * (-Z), axis=1)
S0_col = np.full((N, 1), S0)
S_normal = np.concatenate([S0_col, S0 * np.exp(log_S_normal)], axis=1)
S_anti   = np.concatenate([S0_col, S0 * np.exp(log_S_anti)],   axis=1)
paths = np.concatenate([S_normal, S_anti], axis=0)
price_anti, se_anti = arithmetic_asian_call(paths, K, r, T)

N_qmc = 8192
Z = get_sobol_normals(N_qmc, N_steps, seed=0)
log_S = np.cumsum(drift + diffusion * Z, axis=1)
paths = np.concatenate([np.full((N_qmc, 1), S0), S0 * np.exp(log_S)], axis=1)
price_qmc, se_qmc = arithmetic_asian_call(paths, K, r, T)

rng2 = np.random.default_rng(0)
Z = rng2.standard_normal((N, N_steps))
Z[:, 0] = get_stratified_normals(N, seed=0)
log_S = np.cumsum(drift + diffusion * Z, axis=1)
paths = np.concatenate([np.full((N, 1), S0), S0 * np.exp(log_S)], axis=1)
price_strat, se_strat = arithmetic_asian_call(paths, K, r, T)


price_cv, se_cv = asian_cv_price(S0, K, r, sigma, T, N, N_steps, seed=0)



print(f"{'Method':<15} {'Price':>8} {'SE':>10} {'SE/SE_naive':>12}")
print("-" * 48)
for name, price, se in [
    ("Naive",      price_naive, se_naive),
    ("Antithetic", price_anti,  se_anti),
    ("QMC",        price_qmc,   se_qmc),
    ("Stratified", price_strat, se_strat),
    ("Control CV", price_cv,    se_cv),
]:
    print(f"{name:<15} {price:>8.4f} {se:>10.6f} {se/se_naive:>12.4f}")
