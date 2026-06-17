import numpy as np
from numpy.typing import NDArray

def down_out_call(paths: NDArray, K: float, B: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_min = paths.min(axis=1)
    alive = S_min > B
    payoffs = np.maximum(S_T - K, 0) * alive
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def down_in_call(paths: NDArray, K: float, B: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_min = paths.min(axis=1)
    knocked_in = S_min <= B
    payoffs = np.maximum(S_T - K, 0) * knocked_in
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def up_out_call(paths: NDArray, K: float, B: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_max = paths.max(axis=1)
    alive = S_max < B
    payoffs = np.maximum(S_T - K, 0) * alive
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def up_in_call(paths: NDArray, K: float, B: float, r: float, T: float) -> tuple[float, float]:
    S_T = paths[:, -1]
    S_max = paths.max(axis=1)
    knocked_in = S_max >= B
    payoffs = np.maximum(S_T - K, 0) * knocked_in
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se
