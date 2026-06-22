"""Bates CF = Heston CF × Merton jump component. Imports φ_Heston from Project 1."""
import sys
import importlib.util
import numpy as np

from models import HestonParams

# Load heston_char_fn by absolute path to avoid models package namespace collision
_spec = importlib.util.spec_from_file_location(
    '_heston_char_fn',
    '/Users/janav/Programs/heston_sde/models/characteristic_fn.py',
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
heston_char_fn = _mod.heston_char_fn


def bates_cf(omega, S, r, q, T, v0, kappa, theta, sigma, rho, lam, mu_J, sigma_J):
    """
    Characteristic function of log(S_T) under the Bates model.
    Bates = Heston stochastic vol + Merton compound-Poisson jumps.
    """
    omega = np.asarray(omega, dtype=complex)
    heston_params = HestonParams(v0=v0, kappa=kappa, theta=theta, sigma=sigma, rho=rho)

    # φ_Heston already encodes the GBM drift (r-q) in x0
    phi_heston = heston_char_fn(omega, heston_params, S, r, q, T)

    # jump compensation: subtract expected jump from drift
    jump_comp = lam * (np.exp(mu_J + 0.5 * sigma_J**2) - 1)
    comp_term = np.exp(-1j * omega * jump_comp * T)

    # Poisson-weighted log-normal jumps
    jump_term = np.exp(lam * T * (np.exp(1j * omega * mu_J - 0.5 * sigma_J**2 * omega**2) - 1))

    return phi_heston * comp_term * jump_term
