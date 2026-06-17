import numpy as np
from numpy.typing import NDArray

def arithmetic_asian_call(paths: NDArray, K: float, r: float, T: float,
                           monitoring_indices = None) -> tuple[float, float]:
    if monitoring_indices is None:
        monitoring_indices = range(1, paths.shape[1])
    avg = paths[:, monitoring_indices].mean(axis=1)
    payoffs = np.maximum(avg - K, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def arithmetic_asian_put(paths: NDArray, K: float, r: float, T: float,
                           monitoring_indices = None) -> tuple[float, float]:
    if monitoring_indices is None:
        monitoring_indices = range(1, paths.shape[1])
    avg = paths[:, monitoring_indices].mean(axis=1)
    payoffs = np.maximum(K - avg, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def geometric_asian_call(paths: NDArray, K: float, r: float, T: float,
                         monitoring_indices = None) -> tuple[float, float]:
    if monitoring_indices is None:
        monitoring_indices = range(1, paths.shape[1])
    log_avg = np.log(paths[:, monitoring_indices]).mean(axis=1)
    geo_avg = np.exp(log_avg)
    payoffs = np.maximum(geo_avg - K, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se

def geometric_asian_put(paths: NDArray, K: float, r: float, T: float,
                         monitoring_indices = None) -> tuple[float, float]:
    if monitoring_indices is None:
        monitoring_indices = range(1, paths.shape[1])
    log_avg = np.log(paths[:, monitoring_indices]).mean(axis=1)
    geo_avg = np.exp(log_avg)
    payoffs = np.maximum(K - geo_avg, 0)
    discount = np.exp(-r * T)
    price = discount * np.mean(payoffs)
    se = discount * np.std(payoffs, ddof=1) / np.sqrt(len(payoffs))
    return price, se