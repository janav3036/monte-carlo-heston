import numpy as np
from scipy.stats import norm
from models.gbm import simulate_gbm
from payoffs.european import european_call, european_put
from models.heston_mc import simulate_heston

def bs_call(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def bs_put(S0, K, r, sigma, T):
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)

def test_gbm_vs_bs():
    S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
    N_paths, N_steps = 50_000, 252

    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=42)
    mc_call, _ = european_call(paths, K, r, T)
    mc_put, _  = european_put(paths, K, r, T)

    ref_call = bs_call(S0, K, r, sigma, T)
    ref_put  = bs_put(S0, K, r, sigma, T)

    assert abs(mc_call - ref_call) / ref_call < 0.01, \
        f"Call error too large: MC={mc_call:.4f}, BS={ref_call:.4f}"
    assert abs(mc_put - ref_put) / ref_put < 0.01, \
        f"Put error too large: MC={mc_put:.4f}, BS={ref_put:.4f}"

def test_heston_mc_vs_fft():
    import sys

    # Both projects use 'models' as the package name. Temporarily evict ours
    # so Python resolves the next imports to heston_sde's 'models' package.
    _cache = {k: sys.modules.pop(k)
              for k in list(sys.modules)
              if k == "models" or k.startswith("models.")}
    sys.path.insert(0, "/Users/janav/Programs/heston_sde")

    from models import HestonParams
    from models.heston_fft import carr_madan_price, price_at_strikes

    sys.path.pop(0)
    sys.modules.update(_cache)

    S0, K, r, T = 100.0, 100.0, 0.05, 1.0
    params = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7)

    strikes_fft, prices_fft = carr_madan_price(params, S0, r, q=0.0, T=T, eta=0.05)
    fft_price = price_at_strikes(strikes_fft, prices_fft, target_strikes=[K / S0])[0]

    paths, _ = simulate_heston(S0, r, params.v0, params.kappa, params.theta,
                                params.sigma, params.rho, T,
                                N_paths=100_000, N_steps=300, seed=42)
    mc_price, _ = european_call(paths, K, r, T)

    rel_err = abs(mc_price - fft_price) / fft_price
    assert rel_err < 0.02, \
        f"Heston MC vs FFT error too large: MC={mc_price:.4f}, FFT={fft_price:.4f}, err={rel_err:.4%}"
