import numpy as np
from numpy.typing import NDArray

def lookback_fixed_call(paths: NDArray, K: float, r: float, T: float) -> tuple[float, float]:
    S_max = paths.max(axis=1)
    payoffs = np.maximum(S_max - K, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def lookback_fixed_put(paths: NDArray, K: float, r: float, T: float) -> tuple[float, float]:
    S_min = paths.min(axis=1)
    payoffs = np.maximum(K - S_min , 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def lookback_floating_call(paths: NDArray, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_min = paths.min(axis=1)
    payoffs = S_T - S_min
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se


def lookback_floating_put(paths: NDArray, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_max = paths.max(axis=1)
    payoffs = S_max - S_T 
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se
