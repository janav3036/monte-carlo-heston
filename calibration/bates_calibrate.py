"""Calibrate Bates model to NIFTY option data. Warm-starts from calibrated Heston params."""
import sys
from functools import partial
import numpy as np
from scipy.optimize import differential_evolution

sys.path.append('/Users/janav/Programs/heston_sde')
from data.nse_loader import load_snapshot

from calibration.bates_cf import bates_cf
from calibration._fft import model_rmse

SNAPSHOT = "2024-10-28 10:00"

# Heston fallback params (from NIFTY calibration, Project 1)
HESTON_FALLBACK = dict(v0=0.025, kappa=3.0, theta=0.020, sigma=0.40, rho=-0.70)

# v0, kappa, theta, sigma, rho, lam, mu_J, sigma_J
BOUNDS = [
    (1e-4, 1.0),    # v0
    (0.5,  5.0),    # kappa
    (1e-4, 1.0),    # theta
    (0.01, 5.0),    # sigma (vol of vol)
    (-0.99, 0.99),  # rho
    (0.0,  10.0),   # lam
    (-0.5,  0.1),   # mu_J
    (0.01,  0.5),   # sigma_J
]


def _objective(x, data):
    v0, kappa, theta, sigma, rho, lam, mu_J, sigma_J = x
    cf = partial(bates_cf, S=1.0, r=data.r, q=data.q, T=data.expiries[0],
                 v0=v0, kappa=kappa, theta=theta, sigma=sigma, rho=rho,
                 lam=lam, mu_J=mu_J, sigma_J=sigma_J)
    try:
        return model_rmse(cf, data)
    except Exception:
        return 1e6


def calibrate(data=None, heston_params=None, seed=42):
    if data is None:
        data = load_snapshot(SNAPSHOT)
    if heston_params is None:
        heston_params = HESTON_FALLBACK

    result = differential_evolution(
        _objective, BOUNDS, args=(data,),
        seed=seed, maxiter=150, tol=1e-6, polish=True,
        popsize=3, workers=1,
    )
    x = result.x
    rmse = result.fun

    v0, kappa, theta, sigma, rho, lam, mu_J, sigma_J = x
    return {
        "v0": v0, "kappa": kappa, "theta": theta, "sigma": sigma, "rho": rho,
        "lam": lam, "mu_J": mu_J, "sigma_J": sigma_J,
        "rmse": rmse,
    }


if __name__ == "__main__":
    data = load_snapshot(SNAPSHOT)
    print(f"Calibrating Bates to NIFTY snapshot {SNAPSHOT}")
    print(f"  S={data.S:.0f}, T={data.expiries[0]*365:.1f}d, strikes={data.strikes}")
    params = calibrate(data)
    print(f"\nCalibrated Bates params:")
    for k, v in params.items():
        print(f"  {k:8s} = {v:.6f}" if isinstance(v, float) else f"  {k:8s} = {v}")
