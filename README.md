# Monte Carlo Options Pricing Engine

A high-performance Monte Carlo simulation engine for pricing exotic options under four stochastic models: Black-Scholes GBM, Heston stochastic volatility, Merton jump-diffusion, and Bates (Heston + jumps). All models are calibrated to NIFTY 50 options data via Carr-Madan FFT.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

This project implements a full Monte Carlo pricing pipeline for path-dependent exotic options, with a focus on numerical accuracy, variance reduction, and model comparison. Four increasingly rich stochastic models are calibrated to real Indian equity options data (NIFTY 50), and prices for European, Asian, barrier, and lookback contracts are computed under each model at $N = 100{,}000$ paths. Every module is validated against closed-form benchmarks with hard numerical tolerances before the next phase begins.

---

## Models

### 1. Black-Scholes GBM

$$dS_t = r S_t \, dt + \sigma S_t \, dW_t$$

Simulated exactly in log-space (no discretisation error).

### 2. Heston Stochastic Volatility

$$dS_t = r S_t \, dt + \sqrt{V_t} \, S_t \, dW_t^S$$

$$dV_t = \kappa(\theta - V_t) \, dt + \sigma_v \sqrt{V_t} \, dW_t^V, \quad dW_t^S \, dW_t^V = \rho \, dt$$

Variance process uses truncated Euler with absorption at zero. Correlated Brownians generated via Cholesky decomposition. Validated against Carr-Madan FFT prices (< 0.5% relative error at $N = 100{,}000$).

### 3. Merton Jump-Diffusion

$$dS_t = (r - \lambda \bar{k}) S_t \, dt + \sigma S_t \, dW_t + S_{t^-}(e^J - 1) \, dN_t$$

where $J \sim \mathcal{N}(\mu_J, \sigma_J^2)$, $N_t \sim \text{Poisson}(\lambda t)$, and $\bar{k} = e^{\mu_J + \frac{1}{2}\sigma_J^2} - 1$. Jump counts drawn per step; recovers GBM exactly at $\lambda = 0$.

### 4. Bates (Heston + Jumps)

Combines the Heston variance process with Merton compound Poisson jumps on the asset:

$$dS_t = (r - \lambda \bar{k}) S_t \, dt + \sqrt{V_t} \, S_t \, dW_t^S + S_{t^-}(e^J - 1) \, dN_t$$

$$dV_t = \kappa(\theta - V_t) \, dt + \sigma_v \sqrt{V_t} \, dW_t^V$$

Calibrated via Carr-Madan FFT using the Bates characteristic function, warm-started from Heston parameters.

---

## Variance Reduction

Four methods are implemented and benchmarked on an arithmetic Asian call:

| Method | Description | Achieved SE Ratio |
|---|---|---|
| Antithetic Variates | Pairs each path with its antithetic twin | Var(AV)/Var(naive) < 0.60 |
| Control Variates | Uses geometric Asian analytical price as control; $\hat{\beta}$ estimated from pilot | SE(CV)/SE(naive) < 0.20 |
| Quasi-Monte Carlo | Scrambled Sobol sequences; $N$ must be a power of 2 | Slope ≈ $-0.85$ (vs $-0.50$ naive) |
| Stratified Sampling | Stratifies first Brownian dimension via $\Phi^{-1}$ | Intermediate |

Convergence slopes confirmed on log-log plot (see below).

![Convergence Plot](analysis/convergence.png)

---

## Results

Exotic option prices under all four calibrated models at $N = 100{,}000$ paths, $S_0 = 100$, $r = 5\%$, $T = 1$ year. Values reported as price $\pm\ 2 \cdot \text{SE}$ (95% CI).

| Payoff | GBM | Heston | Merton | Bates |
|---|---|---|---|---|
| European ITM ($K=90$)  | 16.738 ± 0.111 | 17.128 ± 0.095 | 15.960 ± 0.093 | 17.475 ± 0.102 |
| European ATM ($K=100$) | 10.483 ± 0.094 | 10.436 ± 0.078 |  9.250 ± 0.077 | 10.957 ± 0.085 |
| European OTM ($K=110$) |  6.070 ± 0.074 |  5.466 ± 0.057 |  4.683 ± 0.057 |  6.061 ± 0.064 |
| Asian Arithmetic ($K=100$, 21-day) | 10.149 ± 0.091 | 10.095 ± 0.075 | 8.931 ± 0.074 | 10.615 ± 0.082 |
| Down-and-Out Call ($B=90$) |  8.963 ± 0.093 |  8.773 ± 0.078 |  8.542 ± 0.077 |  9.124 ± 0.085 |
| Up-and-Out Call ($B=110$)  |  0.154 ± 0.005 |  0.249 ± 0.007 |  0.277 ± 0.007 |  0.212 ± 0.007 |
| Lookback Fixed-Strike ($K=100$) | 18.371 ± 0.098 | 16.310 ± 0.074 | 15.344 ± 0.078 | 17.372 ± 0.082 |

**Key observations:**
- Jump models (Merton, Bates) reprice OTM options lower, consistent with negative skew from downward jumps ($\mu_J < 0$).
- Heston and Bates produce a volatility smile; GBM cannot replicate skew across strikes.
- Lookback prices are highest across all models — the floating maximum payoff is the most expensive path-dependent contract.

---

## Validation

All modules are tested against closed-form benchmarks with hard numerical tolerances:

| Check | Tolerance |
|---|---|
| GBM European vs. Black-Scholes | < 1% relative error, $N = 50{,}000$ |
| Heston MC vs. Carr-Madan FFT | < 0.5% relative error, $N = 100{,}000$ |
| Geometric Asian MC vs. analytical | < 0.5% relative error, $N = 50{,}000$ |
| Barrier knock-in + knock-out = vanilla | Within $3 \cdot \text{SE}$ |

```bash
pytest tests/ -v
```

---

## Project Structure

```
├── models/                  # Path simulators (GBM, Heston, Merton, Bates)
├── payoffs/                 # Stateless payoff functions (European, Asian, Barrier, Lookback)
├── variance_reduction/      # Antithetic, control variates, QMC, stratified
├── calibration/             # Carr-Madan FFT calibration + model RMSE comparison
├── analysis/                # Convergence plot, variance comparison table, exotic pricing table
├── notebooks/               # End-to-end walkthrough notebook
└── tests/                   # Quantitative validation tests
```

---

## Installation & Usage

```bash
pip install numpy scipy matplotlib pandas pytest
```

```bash
# Run all validation tests
pytest tests/

# Price all exotics under all four models (N=100k)
python analysis/exotic_pricing_table.py

# Variance reduction comparison table (N=10k)
python analysis/variance_comparison.py

# Convergence analysis — log-log RMSE vs N plot (slow)
python analysis/convergence.py

# Calibrate Merton / Bates to NIFTY data
python calibration/merton_calibrate.py
python calibration/bates_calibrate.py

# Model RMSE comparison across moneyness and maturity buckets
python calibration/model_comparison.py
```

Data for calibration lives in `heston-calibration/data/` (Project 1 dependency).

---

## References

- Heston, S. (1993). *A Closed-Form Solution for Options with Stochastic Volatility.* Review of Financial Studies.
- Merton, R. (1976). *Option Pricing when Underlying Stock Returns are Discontinuous.* Journal of Financial Economics.
- Bates, D. (1996). *Jumps and Stochastic Volatility.* Review of Financial Studies.
- Carr, P. & Madan, D. (1999). *Option Valuation Using the Fast Fourier Transform.* Journal of Computational Finance.
- Conze, A. & Viswanathan, R. (1991). *Path Dependent Options: The Case of Lookback Options.* Journal of Finance.
