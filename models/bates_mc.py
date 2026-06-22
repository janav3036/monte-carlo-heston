import numpy as np

def simulate_bates(S0, r, v0, kappa, theta, sigma, rho,
                   lam, mu_J, sigma_J,
                   T, N_paths, N_steps, seed=None):
    rng = np.random.default_rng(seed)
    dt = T / N_steps

    jump_comp = lam * (np.exp(mu_J + 0.5 * sigma_J**2) - 1)

    S_paths = np.zeros((N_paths, N_steps + 1))
    V_paths = np.zeros((N_paths, N_steps + 1))
    S_paths[:, 0] = S0
    V_paths[:, 0] = v0

    for t in range(N_steps):
        Z1 = rng.standard_normal(N_paths)
        Z2 = rng.standard_normal(N_paths)
        Zv = Z1
        Zs = rho * Z1 + np.sqrt(1 - rho**2) * Z2

        V = V_paths[:, t]

        # Heston variance update (truncated Euler)
        V_next = V + kappa * (theta - V) * dt + sigma * np.sqrt(np.maximum(V, 0)) * np.sqrt(dt) * Zv
        V_paths[:, t + 1] = np.maximum(V_next, 0)

        # Merton jump component
        n_jumps = rng.poisson(lam * dt, size=N_paths)
        jump_sizes = np.zeros(N_paths)
        for i in range(N_paths):
            if n_jumps[i] > 0:
                jump_sizes[i] = np.sum(mu_J + sigma_J * rng.standard_normal(n_jumps[i]))

        # Asset log-Euler with jump compensation
        log_S_next = (np.log(S_paths[:, t])
                      + (r - 0.5 * np.maximum(V, 0) - jump_comp) * dt
                      + np.sqrt(np.maximum(V, 0) * dt) * Zs
                      + jump_sizes)
        S_paths[:, t + 1] = np.exp(log_S_next)

    return S_paths, V_paths
