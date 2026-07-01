import numpy as np
import matplotlib.pyplot as plt
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gbm import simulate_gbm
from payoffs.asian import arithmetic_asian_call
from variance_reduction.quasi_mc import get_sobol_normals 
from variance_reduction.stratified import get_stratified_normals


S0, K, r, sigma, T = 100, 100, 0.05, 0.3, 1.0
N_steps = 252
N_REPS = 20
N_VALUES = [128, 256, 512,1024, 2048, 4096, 8192, 16384]

ref_paths = simulate_gbm(S0, r, sigma, T, 100000, N_steps, seed = 42)
true_price, _ = arithmetic_asian_call(ref_paths, K, r, T)

naive_rmse = []
for N in N_VALUES:
    estimates = []
    for rep in range(N_REPS):
        paths = simulate_gbm(S0, r, sigma, T, N, N_steps, seed=rep)
        price, _ = arithmetic_asian_call(paths, K, r, T)
        estimates.append(price)
    rmse = np.sqrt(np.mean((np.array(estimates) - true_price)**2))
    naive_rmse.append(rmse)

antithetic_rmse = []
for N in N_VALUES:
    estimates = []
    dt = T / N_steps
    for rep in range(N_REPS):
        rng = np.random.default_rng(rep)
        Z =rng.standard_normal((N, N_steps))
        drift = (r - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt)
        log_S_normal = np.cumsum(drift + diffusion * Z, axis=1)
        log_S_anti = np.cumsum(drift + diffusion * (-Z), axis=1)
        S0_col = np.full((N, 1), S0)
        S_normal = np.concatenate([S0_col, S0 * np.exp(log_S_normal)], axis=1)
        S_anti   = np.concatenate([S0_col, S0 * np.exp(log_S_anti)],   axis=1)
        paths = np.concatenate([S_normal, S_anti], axis=0)
        price, _ = arithmetic_asian_call(paths, K, r, T)
        estimates.append(price)
    rmse = np.sqrt(np.mean((np.array(estimates) - true_price)**2))
    antithetic_rmse.append(rmse)

qmc_rmse = []
for N in N_VALUES:
    estimates = []
    dt = T / N_steps
    for rep in range(N_REPS):
        Z = get_sobol_normals(N, N_steps, seed=rep)
        drift = (r - 0.5 * sigma**2) * dt
        diffusion = sigma * np.sqrt(dt)
        log_S = np.cumsum(drift + diffusion * Z, axis=1)
        paths = np.concatenate([np.full((N, 1), S0), S0 * np.exp(log_S)], axis=1)
        price, _ = arithmetic_asian_call(paths, K, r, T)
        estimates.append(price)
    rmse = np.sqrt(np.mean((np.array(estimates) - true_price)**2))
    qmc_rmse.append(rmse)

stratified_rmse = []
for N in N_VALUES:
    estimates = []
    dt = T / N_steps
    for rep in range(N_REPS):
        rng = np.random.default_rng(rep)
        Z = rng.standard_normal((N, N_steps))
        Z[:, 0] = get_stratified_normals(N, seed=rep)
        log_S = np.cumsum(((r - 0.5 * sigma**2) * dt) + (sigma * np.sqrt(dt)) * Z, axis=1)
        paths = np.concatenate([np.full((N, 1), S0), S0 * np.exp(log_S)], axis=1)
        price, _ = arithmetic_asian_call(paths, K, r, T)
        estimates.append(price)
    rmse = np.sqrt(np.mean((np.array(estimates) - true_price)**2))
    stratified_rmse.append(rmse)

fig, ax = plt.subplots(figsize=(8, 5))
N_arr = np.array(N_VALUES)

ax.loglog(N_arr, naive_rmse,      'o-', label='Naive MC')
ax.loglog(N_arr, antithetic_rmse, 's-', label='Antithetic')
ax.loglog(N_arr, qmc_rmse,        '^-', label='QMC (Sobol)')
ax.loglog(N_arr, stratified_rmse, 'd-', label='Stratified')

ax.set_xlabel('N paths')
ax.set_ylabel('RMSE')
ax.set_title('Convergence of VR Methods')
ax.legend()
plt.tight_layout()
plt.savefig('analysis/convergence.png', dpi=150)
print(f"True price: {true_price:.4f}")
print("Saved analysis/convergence.png")