import numpy as np
from numpy.typing import NDArray

def simulate_heston(S0: float, r: float, v0: float, kappa: float, theta: float,
                    sigma: float, rho: float, T: float,
                    N_paths: int, N_steps: int, seed=None) -> tuple[NDArray, NDArray]:
    rng = np.random.default_rng(seed)
    dt = T / N_steps

    S = np.zeros((N_paths, N_steps + 1))
    V = np.zeros((N_paths, N_steps + 1))
    S[:, 0] = S0
    V[:, 0] = v0

    for t in range(N_steps):
        Z1 = rng.standard_normal(N_paths)
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * rng.standard_normal(N_paths)


        V_t = np.maximum(V[:, t], 0)

        V[:, t+1] = np.maximum(V[:, t] + kappa * (theta - V[:, t]) * dt
                                + sigma * np.sqrt(V_t * dt) * Z2, 0)
        S[:, t+1] = S[:, t] * np.exp((r - 0.5 * V_t) * dt + np.sqrt(V_t * dt) * Z1)

    return S, V
