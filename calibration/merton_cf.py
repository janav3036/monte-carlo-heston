import numpy as np


def merton_cf(omega, S, r, q, T, sigma, lam, mu_J, sigma_J):
    """Characteristic function of log(S_T) under Merton jump-diffusion."""
    omega = np.asarray(omega, dtype=complex)
    x0 = np.log(S) + (r - q) * T

    jump_comp = lam * (np.exp(mu_J + 0.5 * sigma_J**2) - 1)

    gbm_term  = 1j * omega * x0 - 0.5 * sigma**2 * T * (omega**2 + 1j * omega)
    comp_term = -1j * omega * jump_comp * T
    jump_term = lam * T * (np.exp(1j * omega * mu_J - 0.5 * sigma_J**2 * omega**2) - 1)

    return np.exp(gbm_term + comp_term + jump_term)
