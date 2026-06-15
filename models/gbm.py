import numpy as np

def simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed = None):
    rng = np.random.default_rng(seed)
    dt = T / N_steps

    log_S = np.zeros((N_paths, N_steps + 1))
    log_S[:, 0] = np.log(S0)

    drift = (r - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    Z = rng.standard_normal((N_paths, N_steps))
    log_S[:, 1:] = log_S[:, 0:1] + np.cumsum(drift + diffusion * Z, axis=1)

    return np.exp(log_S)