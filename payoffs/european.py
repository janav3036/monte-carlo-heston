import numpy as np
from numpy.typing import NDArray

def european_call(paths: NDArray, K: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    payoffs = np.maximum(S_T - K, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return (price, se)

def european_put(paths: NDArray, K: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    payoffs = np.maximum(K - S_T, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return (price, se)