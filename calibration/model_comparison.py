"""RMSE comparison: BS / Heston / Merton / Bates against NIFTY option data."""
import sys
from functools import partial
import numpy as np

import importlib.util
sys.path.append('/Users/janav/Programs/heston_sde')
from data.nse_loader import load_snapshot
from models import HestonParams

# Load Heston CF by path to avoid models package namespace collision
_spec = importlib.util.spec_from_file_location(
    '_heston_char_fn', '/Users/janav/Programs/heston_sde/models/characteristic_fn.py')
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
heston_char_fn = _mod.heston_char_fn

from calibration.merton_cf import merton_cf
from calibration.bates_cf import bates_cf
from calibration._fft import carr_madan_prices, bs_iv, model_rmse
from calibration.merton_calibrate import calibrate as calibrate_merton
from calibration.bates_calibrate import calibrate as calibrate_bates

SNAPSHOT = "2024-10-28 10:00"

# Calibrated Heston params from Project 1 — fallback if Project 1 not importable
HESTON_PARAMS = dict(v0=0.025, kappa=3.0, theta=0.020, sigma=0.40, rho=-0.70)
try:
    from calibration.calibrate import calibrate as _heston_calibrate
    from calibration.objective import heston_rmse as _heston_rmse
    _heston_available = True
except ImportError:
    _heston_available = False


def _bs_rmse(data):
    """Flat BS: fit a single ATM implied vol and evaluate RMSE across strikes."""
    T = data.expiries[0]
    atm_iv = np.mean(data.market_ivs[0])
    errors = []
    for K, mkt_iv in zip(data.strikes, data.market_ivs[0]):
        if np.isnan(mkt_iv):
            continue
        errors.append(atm_iv - mkt_iv)
    return float(np.sqrt(np.mean(np.array(errors)**2)))


def _heston_rmse_local(data, hp):
    heston_params = HestonParams(**hp)
    cf = lambda omega: heston_char_fn(omega, heston_params, 1.0, data.r, data.q, data.expiries[0])
    return model_rmse(cf, data)


def _moneyness_bucket(K, S):
    m = K / S
    if m < 0.99:
        return "OTM put"
    elif m <= 1.01:
        return "ATM"
    else:
        return "OTM call"


def run_comparison(snapshot=SNAPSHOT):
    data = load_snapshot(snapshot)
    print(f"\nSnapshot : {snapshot}")
    print(f"Spot     : {data.S:.0f}  |  T = {data.expiries[0]*365:.1f} days")
    print(f"Strikes  : {data.strikes}")
    print(f"Mkt IVs  : {np.round(data.market_ivs[0]*100, 2)} %\n")

    print("Calibrating models (this may take a minute)...")

    # --- Black-Scholes (flat vol) ---
    bs_rmse = _bs_rmse(data)

    # --- Heston ---
    try:
        from calibration.calibrate import calibrate as heston_cal
        heston_result = heston_cal(data)
        hp = {k: getattr(heston_result.params, k) for k in ("v0","kappa","theta","sigma","rho")}
        heston_rmse_val = heston_result.rmse
        print(f"  Heston calibrated: RMSE={heston_rmse_val:.6f}")
    except Exception:
        hp = HESTON_PARAMS
        heston_rmse_val = _heston_rmse_local(data, hp)
        print(f"  Heston (fallback params): RMSE={heston_rmse_val:.6f}")

    # --- Merton ---
    m_params = calibrate_merton(data)
    merton_rmse_val = m_params["rmse"]
    print(f"  Merton calibrated: RMSE={merton_rmse_val:.6f}")

    # --- Bates ---
    b_params = calibrate_bates(data, heston_params=hp)
    bates_rmse_val = b_params["rmse"]
    print(f"  Bates calibrated:  RMSE={bates_rmse_val:.6f}")

    # ---- Summary table ----
    print("\n" + "="*50)
    print(f"{'Model':<12} {'RMSE (IV pts)':>16}")
    print("-"*30)
    for name, rmse in [("BS (flat)", bs_rmse), ("Heston", heston_rmse_val),
                        ("Merton", merton_rmse_val), ("Bates", bates_rmse_val)]:
        print(f"  {name:<12} {rmse*100:>10.4f} bp")

    # ---- Per-strike breakdown ----
    T = data.expiries[0]
    print(f"\n{'Strike':>8}  {'Moneyness':>10}  {'Mkt IV%':>8}  "
          f"{'BS':>8}  {'Heston':>8}  {'Merton':>8}  {'Bates':>8}")
    print("-"*72)

    # compute model IV grids
    atm_iv = float(np.nanmean(data.market_ivs[0]))

    heston_params_obj = HestonParams(**hp)
    heston_cf_fn = lambda omega: heston_char_fn(omega, heston_params_obj, 1.0, data.r, data.q, T)
    h_model_prices = carr_madan_prices(heston_cf_fn, data.S, data.r, T, data.strikes)

    merton_cf_fn = partial(merton_cf, S=1.0, r=data.r, q=data.q, T=T,
                           sigma=m_params["sigma"], lam=m_params["lam"],
                           mu_J=m_params["mu_J"], sigma_J=m_params["sigma_J"])
    m_model_prices = carr_madan_prices(merton_cf_fn, data.S, data.r, T, data.strikes)

    bates_cf_fn = partial(bates_cf, S=1.0, r=data.r, q=data.q, T=T,
                          v0=b_params["v0"], kappa=b_params["kappa"],
                          theta=b_params["theta"], sigma=b_params["sigma"],
                          rho=b_params["rho"], lam=b_params["lam"],
                          mu_J=b_params["mu_J"], sigma_J=b_params["sigma_J"])
    b_model_prices = carr_madan_prices(bates_cf_fn, data.S, data.r, T, data.strikes)

    for K, mkt_iv, hp_, mp_, bp_ in zip(data.strikes, data.market_ivs[0],
                                          h_model_prices, m_model_prices, b_model_prices):
        bucket = _moneyness_bucket(K, data.S)
        h_iv = bs_iv(hp_, data.S, K, data.r, T)
        m_iv = bs_iv(mp_, data.S, K, data.r, T)
        b_iv = bs_iv(bp_, data.S, K, data.r, T)
        print(f"  {K:>6.0f}  {bucket:>10}  {mkt_iv*100:>7.3f}%  "
              f"{atm_iv*100:>7.3f}%  "
              f"{h_iv*100 if not np.isnan(h_iv) else float('nan'):>7.3f}%  "
              f"{m_iv*100 if not np.isnan(m_iv) else float('nan'):>7.3f}%  "
              f"{b_iv*100 if not np.isnan(b_iv) else float('nan'):>7.3f}%")

    return {
        "bs": bs_rmse, "heston": heston_rmse_val,
        "merton": merton_rmse_val, "bates": bates_rmse_val,
    }


if __name__ == "__main__":
    run_comparison()
