import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gbm import simulate_gbm
from models.heston_mc import simulate_heston
from models.bates_mc import simulate_bates
from models.merton_mc import simulate_merton

from payoffs.european import european_call
from payoffs.asian import arithmetic_asian_call
from payoffs.barrier import up_out_call, down_out_call
from payoffs.lookback import lookback_fixed_call

S0 = 100.0
r = 0.05
T = 1.0
K = 100.0
N_PATHS = 100_000
N_STEPS = 252
SEED = 42

GBM_PARAMS = {"sigma": 0.2}
HESTON_PARAMS = {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "sigma": 0.3, "rho": -0.7}
MERTON_PARAMS = {"sigma": 0.15, "lam": 0.5, "mu_J": -0.05, "sigma_J": 0.1}
BATES_PARAMS = {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "sigma": 0.3, "rho": -0.7, "lam": 0.5, "mu_J": -0.05, "sigma_J": 0.1}

def get_paths(model):
    if model == "GBM":
        return simulate_gbm(S0, r, GBM_PARAMS["sigma"], T, N_PATHS, N_STEPS, SEED)
    elif model == "Heston":
        S, _ = simulate_heston(S0, r, T=T, N_paths=N_PATHS, N_steps=N_STEPS, seed=SEED, **HESTON_PARAMS)
        return S
    elif model == "Merton":
        return simulate_merton(S0, r, T=T, N_paths=N_PATHS, N_steps=N_STEPS, seed=SEED, **MERTON_PARAMS)
    elif model == "Bates":
        S, _ = simulate_bates(S0, r, T=T, N_paths=N_PATHS, N_steps=N_STEPS, seed=SEED, **BATES_PARAMS)
        return S

def price_all(model):
    paths = get_paths(model)

    # European: three strikes
    e_itm, e_itm_se = european_call(paths, K=90,  r=r, T=T)
    e_atm, e_atm_se = european_call(paths, K=100, r=r, T=T)
    e_otm, e_otm_se = european_call(paths, K=110, r=r, T=T)

    # Asian arithmetic (21 monitoring points)
    mon = list(range(N_STEPS - 20, N_STEPS + 1))
    a_price, a_se = arithmetic_asian_call(paths, K=K, r=r, T=T, monitoring_indices=mon)

    # Barriers (B = 90% and 110% of S0)
    do_price, do_se = down_out_call(paths, K=K, r=r, T=T, B=90.0)
    uo_price, uo_se = up_out_call(paths,   K=K, r=r, T=T, B=110.0)

    # Lookback fixed-strike
    lb_price, lb_se = lookback_fixed_call(paths, K=K, r=r, T=T)

    return {
        "European ITM (K=90)":  (e_itm,  e_itm_se),
        "European ATM (K=100)": (e_atm,  e_atm_se),
        "European OTM (K=110)": (e_otm,  e_otm_se),
        "Asian Arith (K=100)":  (a_price, a_se),
        "Down-Out (B=90)":      (do_price, do_se),
        "Up-Out (B=110)":       (uo_price, uo_se),
        "Lookback Fixed (K=100)":(lb_price, lb_se),
    }

if __name__ == "__main__":
    models = ["GBM", "Heston", "Merton", "Bates"]
    results = {m: price_all(m) for m in models}

    payoffs = list(results["GBM"].keys())
    header = f"{'Payoff':<26}" + "".join(f"{m:>22}" for m in models)
    print(header)
    print("-" * len(header))

    for payoff in payoffs:
        row = f"{payoff:<26}"
        for m in models:
            price, se = results[m][payoff]
            row += f"  {price:7.3f} ± {2*se:.3f}  "
        print(row)