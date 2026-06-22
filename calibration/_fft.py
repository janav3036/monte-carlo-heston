"""
Carr-Madan option pricing — vectorized trapezoidal integration.
Evaluates the CF at all frequency nodes in one batch (fast for any maturity).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

ALPHA   = 1.5
N_FFT   = 4096
ETA     = 0.05     # kept for carr_madan_fft (bulk FFT use only)
V_MAX   = 600.0    # upper truncation of frequency integral
N_TRAP  = 512      # trapezoidal nodes: balances speed vs accuracy

# Pre-compute frequency grid once (module level, reused across calls)
_V_GRID = np.linspace(1e-6, V_MAX, N_TRAP)   # avoid v=0 singularity
_DV     = _V_GRID[1] - _V_GRID[0]


def carr_madan_prices(cf, S, r, T, strikes, alpha=ALPHA):
    """
    Price a vector of strikes via vectorized CM trapezoidal integration.
    cf: normalized CF callable with S=1.0, accepts complex array -> complex array.
    Returns call prices in dollars.
    """
    k_vec  = np.log(np.asarray(strikes) / S)     # (n_strikes,) log-moneyness
    omega  = _V_GRID - (alpha + 1) * 1j           # (N_TRAP,) shifted frequencies
    phi    = cf(omega)                             # (N_TRAP,) complex CF values
    denom  = alpha**2 + alpha - _V_GRID**2 + 1j * (2 * alpha + 1) * _V_GRID
    weight = np.exp(-r * T) * phi / denom          # (N_TRAP,)

    # Broadcast: (N_TRAP, 1) × (1, n_strikes) → (N_TRAP, n_strikes)
    phase    = np.exp(-1j * _V_GRID[:, None] * k_vec[None, :])
    integrand = np.real(weight[:, None] * phase)   # (N_TRAP, n_strikes)

    integral  = np.trapezoid(integrand, _V_GRID, axis=0)   # (n_strikes,)
    prices    = np.exp(-alpha * k_vec) / np.pi * integral * S
    return np.clip(prices, 0, None)


def cm_price(cf, S, r, T, K, alpha=ALPHA):
    """Single-strike convenience wrapper."""
    return float(carr_madan_prices(cf, S, r, T, np.array([K]), alpha=alpha)[0])


def carr_madan_fft(cf, S, r, T, alpha=ALPHA, n_fft=N_FFT, eta=ETA):
    """
    Bulk FFT pricer — fast but inaccurate for very short T.
    Returns (strikes, prices) on a wide grid; use price_at_strikes to interpolate.
    cf must use S=1.0 normalization.
    """
    lam = 2 * np.pi / (n_fft * eta)
    b   = n_fft * lam / 2

    omega = np.arange(n_fft) * eta
    j     = np.arange(n_fft)
    w     = (eta / 3) * (3 + (-1)**j)
    w[0] -= eta / 3

    shifted = omega - (alpha + 1) * 1j
    phi     = cf(shifted)
    denom   = alpha**2 + alpha - omega**2 + 1j * (2 * alpha + 1) * omega
    psi     = w * np.exp(-r * T) * phi / denom * np.exp(1j * omega * b)

    fft_vals = np.fft.fft(psi)
    k_grid   = -b + lam * np.arange(n_fft)
    prices   = np.exp(-alpha * k_grid) / np.pi * np.real(fft_vals)
    prices   = np.clip(prices, 0, None) * S
    strikes  = np.exp(k_grid) * S

    return strikes, prices


def price_at_strikes(strikes_fft, prices_fft, target_strikes):
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(strikes_fft, prices_fft)
    return np.clip(cs(target_strikes), 0, None)


def bs_iv(price, S, K, r, T):
    """Black-Scholes implied vol via Brent's method. Returns nan on failure."""
    intrinsic = max(S - K * np.exp(-r * T), 0.0)
    if price <= intrinsic + 1e-8:
        return np.nan

    def obj(sigma):
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2) - price

    try:
        return brentq(obj, 1e-6, 10.0, xtol=1e-8)
    except Exception:
        return np.nan


def model_rmse(cf, data):
    """RMSE of model IVs vs market IVs using CM quadrature pricing."""
    errors = []
    for i, T in enumerate(data.expiries):
        model_prices = carr_madan_prices(cf, data.S, data.r, T, data.strikes)
        model_ivs = np.array([bs_iv(p, data.S, K, data.r, T)
                               for p, K in zip(model_prices, data.strikes)])
        market_ivs = data.market_ivs[i]
        mask = ~np.isnan(model_ivs) & ~np.isnan(market_ivs)
        if mask.sum() == 0:
            return 1e6
        errors.append(model_ivs[mask] - market_ivs[mask])

    return float(np.sqrt(np.mean(np.concatenate(errors)**2)))
