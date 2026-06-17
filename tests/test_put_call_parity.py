import numpy as np
from models.gbm import simulate_gbm
from payoffs.european import european_call, european_put

def test_put_call_parity():
    S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
    N_paths, N_steps = 100_000, 252

    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=7)
    call_price, call_se = european_call(paths, K, r, T)
    put_price, put_se   = european_put(paths, K, r, T)

    lhs = call_price - put_price
    rhs = S0 - K * np.exp(-r * T)
    S_T = paths[:, -1]
    diff_payoffs = S_T - K
    combined_se = np.exp(-r * T) * np.std(diff_payoffs, ddof=1) / np.sqrt(len(diff_payoffs))

    assert abs(lhs - rhs) < 3 * combined_se, \
        f"Put-call parity failed: C-P={lhs:.4f}, S0-Ke^-rT={rhs:.4f}"
