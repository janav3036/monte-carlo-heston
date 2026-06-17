import numpy as np
from models.gbm import simulate_gbm
from payoffs.european import european_call
from payoffs.barrier import down_out_call, down_in_call, up_out_call, up_in_call

S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1.0
N_paths, N_steps = 100_000, 252

def test_down_barrier_parity():
    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=1)
    B = 90.0
    do_price, do_se = down_out_call(paths, K, B, r, T)
    di_price, di_se = down_in_call(paths, K, B, r, T)
    vanilla, van_se = european_call(paths, K, r, T)

    diff = abs((do_price + di_price) - vanilla)
    combined_se = np.sqrt(do_se**2 + di_se**2 + van_se**2)
    assert diff < 3 * combined_se, \
        f"Down parity failed: DO+DI={do_price+di_price:.4f}, vanilla={vanilla:.4f}"

def test_up_barrier_parity():
    paths = simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=2)
    B = 110.0
    uo_price, uo_se = up_out_call(paths, K, B, r, T)
    ui_price, ui_se = up_in_call(paths, K, B, r, T)
    vanilla, van_se = european_call(paths, K, r, T)

    diff = abs((uo_price + ui_price) - vanilla)
    combined_se = np.sqrt(uo_se**2 + ui_se**2 + van_se**2)
    assert diff < 3 * combined_se, \
        f"Up parity failed: UO+UI={uo_price+ui_price:.4f}, vanilla={vanilla:.4f}"
