import numpy as np

def simulate_heston_antithetic(S0, r, v0, kappa, theta, sigma_v, rho,
                               T, N_paths, N_steps, seed = None):
    rng = np.random.default_rng(seed)
    Z1 = rng.standard_normal((N_paths, N_steps))
    Z2 = rng.standard_normal((N_paths, N_steps))

    def _simulate(z1, z2):
        dt = T / N_steps
        S = np.zeros((N_paths, N_steps + 1))
        V = np.zeros((N_paths, N_steps + 1))
        S[:, 0] = S0
        V[:, 0] = v0
        for t in range(N_steps):
            V_pos = np.maximum(V[:, t], 0)
            sqrt_V = np.sqrt(V_pos)
            W_V = z1[:, t]
            W_S = rho * z1[:, t] + np.sqrt(1 - rho**2) * z2[:, t]
            V[:, t+1] = V[:, t] + kappa*(theta-V_pos)*dt + sigma_v*sqrt_V*np.sqrt(dt)*W_V
            S[:, t+1] = S[:, t] * np.exp((r-0.5*V_pos)*dt + sqrt_V*np.sqrt(dt)*W_S)
        return S
    S_normal = _simulate(Z1, Z2)
    S_anti = _simulate(-Z1, -Z2)
    return np.concatenate([S_normal, S_anti], axis=0)