"""Calibrate Merton jump-diffusion to NIFTY option data via Carr-Madan FFT."""
import sys
from functools import partial
import numpy as np
from scipy.optimize import differential_evolution

sys.path.append('/Users/janav/Programs/heston_sde')
from data.nse_loader import load_snapshot

from calibration.merton_cf import merton_cf
from calibration._fft import model_rmse

SNAPSHOT = "2024-10-28 10:00"

# sigma, lam, mu_J, sigma_J
BOUNDS = [
    (0.01, 1.0),    # sigma
    (0.0,  10.0),   # lam
    (-0.5,  0.1),   # mu_J
    (0.01,  0.5),   # sigma_J
]


def _objective(x, data):
    sigma, lam, mu_J, sigma_J = x
    cf = partial(merton_cf, S=1.0, r=data.r, q=data.q,
                 T=data.expiries[0], sigma=sigma, lam=lam,
                 mu_J=mu_J, sigma_J=sigma_J)
    try:
        return model_rmse(cf, data)
    except Exception:
        return 1e6


def calibrate(data=None, seed=42):
    if data is None:
        data = load_snapshot(SNAPSHOT)

    result = differential_evolution(
        _objective, BOUNDS, args=(data,),
        seed=seed, maxiter=150, tol=1e-6, polish=True,
        popsize=3, workers=1,
    )
    sigma, lam, mu_J, sigma_J = result.x
    return {
        "sigma": sigma, "lam": lam, "mu_J": mu_J, "sigma_J": sigma_J,
        "rmse": result.fun, "success": result.success,
    }


if __name__ == "__main__":
    data = load_snapshot(SNAPSHOT)
    print(f"Calibrating Merton to NIFTY snapshot {SNAPSHOT}")
    print(f"  S={data.S:.0f}, T={data.expiries[0]*365:.1f}d, strikes={data.strikes}")
    params = calibrate(data)
    print(f"\nCalibrated Merton params:")
    for k, v in params.items():
        print(f"  {k:8s} = {v:.6f}" if isinstance(v, float) else f"  {k:8s} = {v}")
