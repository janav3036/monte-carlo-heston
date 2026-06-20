import numpy as np
from scipy.stats import norm
from scipy.stats.qmc import Sobol

def get_sobol_normals(N_paths, N_dims, seed = None):
    assert (N_paths & (N_paths - 1)) == 0, "N_paths should be power of 2"
    sampler = Sobol(d=N_dims, scramble=True, seed=seed)
    samples = sampler.random(N_paths)
    return norm.ppf(samples)

def simulate_heston_qmc(S0, r, v0, kappa, theta, sigma_v, rho,
                        T, N_paths, N_steps, seed=None):
    assert (N_paths & (N_paths-1)) == 0, "N_paths must be a power of 2"
    normals = get_sobol_normals(N_paths, 2*N_steps, seed=seed)
    Z1 = normals[:, :N_steps]
    Z2 = normals[:, N_steps:]

    dt = T / N_steps
    S = np.zeros((N_paths, N_steps + 1))
    V = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0
    V[:, 0] = v0

    for t in range(N_steps):
        V_pos = np.maximum(V[:, t], 0)
        sqrt_V = np.sqrt(V_pos)
        W_V = Z1[:, t]
        W_S = rho * Z1[:, t] + np.sqrt(1 - rho**2) * Z2[:, t]
        V[:, t+1] = V[:, t] + kappa*(theta - V_pos)*dt + sigma_v*sqrt_V*np.sqrt(dt)*W_V
        S[:, t+1] = S[:, t] * np.exp((r - 0.5*V_pos)*dt + sqrt_V*np.sqrt(dt)*W_S)

    return S