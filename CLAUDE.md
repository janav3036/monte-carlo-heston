# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

---

## Project Overview

`mc-options-pricing` is a Monte Carlo pricing engine for exotic options under four models: GBM, Heston, Merton jump-diffusion, and Bates (Heston + Merton jumps). It builds directly on `heston-calibration/` (Project 1), which provides the FFT pricer and calibrated Heston parameters used here for validation and model comparison.

Full specification: [project_3_monte_carlo.md](project_3_monte_carlo.md)

---

## Commands

```bash
# Install dependencies
pip install numpy scipy matplotlib pandas pytest

# Run all tests
pytest tests/

# Run a single test file
pytest tests/test_european_validation.py -v

# Run a specific test
pytest tests/test_european_validation.py::test_gbm_vs_bs -v

# Run convergence analysis (slow — writes plot to analysis/)
python analysis/convergence.py

# Price all exotics under all four calibrated models
python analysis/exotic_pricing_table.py

# Calibrate Merton to NIFTY data
python calibration/merton_calibrate.py

# Calibrate Bates to NIFTY data
python calibration/bates_calibrate.py

# Model RMSE comparison (BS / Heston / Merton / Bates)
python calibration/model_comparison.py
```

---

## Architecture

### Module Responsibilities

| Directory | Purpose |
|---|---|
| `models/` | Path simulators — each returns `np.ndarray` of shape `(N_paths, N_steps+1)` |
| `payoffs/` | Stateless payoff functions — take a paths array, return `(price, SE)` |
| `variance_reduction/` | Wrappers/generators that replace or augment path simulators |
| `calibration/` | Characteristic functions + Carr-Madan FFT calibration to NIFTY data |
| `analysis/` | Standalone scripts that produce tables/plots for deliverables |
| `tests/` | Quantitative validation tests with hard numerical tolerances |

### Key Cross-Module Dependency

`calibration/bates_cf.py` **imports** `φ_Heston` from `heston-calibration/models/characteristic_fn.py` — do not rewrite it. `calibration/model_comparison.py` imports calibrated Heston parameters from Project 1 output, with hardcoded fallback params for standalone runs.

### Discretization Schemes

- **GBM**: log-Euler (exact) — never naive Euler on S directly
- **Heston variance**: truncated Euler — `V(t+Δt) = max(0, ...)` absorption
- **Merton/Bates jumps**: draw `n ~ Poisson(λ·Δt)` per step, sum `n` log-normal jumps
- Correlated Brownians via Cholesky: `Z₂ = ρ·Z₁* + √(1-ρ²)·Z₂*`

### Variance Reduction Design

Antithetic and QMC wrappers return concatenated paths of shape `(2·N_paths, N_steps+1)` — the caller averages payoffs across the two halves. Control variate logic is self-contained in `variance_reduction/control_variates.py` (runs a pilot, estimates β, applies correction internally).

### Validation Philosophy

Each module has a quantitative gate before the next phase begins. Tests encode these gates with hard tolerances (not just "it runs"):
- GBM European vs Black-Scholes: < 1% relative error at N=50k
- Heston MC vs FFT: < 0.5% at N=100k (primary correctness check)
- Geometric Asian MC vs analytical: < 0.5% at N=50k
- Barrier parity (knock-in + knock-out = vanilla): within 3·SE

---

## Build Phases

Work through phases in order. Each phase ends with passing tests before the next begins.

### Phase 1 — Simulation Foundation
**Steps 1–3 | Files: `models/gbm.py`, `payoffs/european.py`, `models/heston_mc.py`**

Goal: a validated Heston simulator whose European prices match FFT within 0.5%.
Test: `pytest tests/test_european_validation.py`

1. `models/gbm.py` — `simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed)` → `(N_paths, N_steps+1)`
2. `payoffs/european.py` — `european_call / european_put` → `(price, SE)`; validate put-call parity
3. `models/heston_mc.py` — `simulate_heston(...)` → `(S_paths, V_paths)`; validate against FFT with params `S0=100, K=100, T=1, r=0.05, v0=0.04, κ=2, θ=0.04, σ=0.3, ρ=-0.7`

---

### Phase 2 — Exotic Payoffs
**Steps 4–6 | Files: `payoffs/asian.py`, `payoffs/barrier.py`, `payoffs/lookback.py`**

Goal: all path-dependent payoff types implemented and parity tests passing.
Tests: `pytest tests/test_barrier_parity.py tests/test_asian_control.py tests/test_put_call_parity.py`

4. `payoffs/asian.py` — arithmetic + geometric, call + put, with `monitoring_indices`
5. `payoffs/barrier.py` — down-out, up-out, down-in, up-in; parity: `down_out + down_in = european`
6. `payoffs/lookback.py` — fixed-strike and floating-strike; validate fixed-strike under GBM vs Conze-Viswanathan (1991)

---

### Phase 3 — Variance Reduction
**Steps 7–10 | Files: `variance_reduction/`**

Goal: all four VR methods implemented; convergence analysis shows QMC ~O(N⁻¹) vs naive O(N⁻⁰·⁵).
Test: `pytest tests/test_asian_control.py`; then run `python analysis/variance_comparison.py`

7. `variance_reduction/antithetic.py` — `simulate_heston_antithetic(...)` → `(2N, T+1)` concatenated paths; target `Var(AV)/Var(naive) < 0.6`
8. `variance_reduction/control_variates.py` — `asian_cv_price(...)` with pilot β estimation; target `SE(CV)/SE(naive) < 0.2`
9. `variance_reduction/quasi_mc.py` — `get_sobol_normals(N_paths, N_dims)` + `simulate_heston_qmc(...)`; N_paths **must** be a power of 2; always `scramble=True`
10. `variance_reduction/stratified.py` — `get_stratified_normals(N_paths)` stratifying first dimension via `Φ⁻¹`

---

### Phase 4 — Jump Models
**Steps 11–12 | Files: `models/merton_mc.py`, `models/bates_mc.py`**

Goal: Merton and Bates simulators, each validated. Bates = Heston variance update + Merton jump on asset.

11. `models/merton_mc.py` — at λ=0 must match GBM; at λ>0 compare to `merton_european_call_analytical()` (include the Poisson-weighted BS series in this file)
12. `models/bates_mc.py` — `simulate_bates(S0, r, v0, κ, θ, σ, ρ, λ, μ_J, σ_J, T, N_paths, N_steps, seed)` → `(S_paths, V_paths)`

---

### Phase 5 — Calibration
**Steps 13–15 | Files: `calibration/`**

Goal: Merton and Bates calibrated to NIFTY data; model comparison RMSE table produced.
Data lives in `heston-calibration/data/` — import `nse_loader.py` directly; do not re-download.

13. `calibration/merton_cf.py` + `calibration/merton_calibrate.py` — Carr-Madan FFT pipeline (same structure as Project 1); bounds: σ∈(0.01,1), λ∈(0,10), μ_J∈(-0.5,0.1), σ_J∈(0.01,0.5)
14. `calibration/bates_cf.py` + `calibration/bates_calibrate.py` — import `φ_Heston` from Project 1; warm-start from calibrated Heston + μ_J=-0.05, σ_J=0.1, λ=1.0
15. `calibration/model_comparison.py` — RMSE table for BS / Heston / Merton / Bates, broken down by moneyness bucket and maturity

---

### Phase 6 — Analysis & Deliverables
**Steps 16–18 + notebook | Files: `analysis/`, `notebooks/`**

Goal: convergence plot, variance comparison table, exotic pricing table, and polished notebook.

16. `analysis/convergence.py` — for N in `[128, 256, 512, 1024, 2048, 4096, 8192, 16384]`, run 20 replications per VR method; plot log(RMSE) vs log(N); expected slopes: naive ≈ -0.5, QMC ≈ -0.8 to -1.0
17. `analysis/variance_comparison.py` — at N=10,000 fixed, table of `price ± SE` and `SE/SE_naive` for all five methods
18. `analysis/exotic_pricing_table.py` — price European (3 strikes), Asian arithmetic (21-day), down-and-out call (B=90%), up-and-out call (B=110%), lookback fixed-strike under all four calibrated models; N=100,000 paths; report `price ± 2·SE`

Final: `notebooks/01_mc_walkthrough.ipynb` — one exotic, one VR method, the convergence plot end-to-end.

---

## Numerical Constants & Tolerances

| Check | Tolerance |
|---|---|
| GBM European vs BS | < 1% relative error, N=50k |
| Heston MC vs FFT | < 0.5% relative error, N=100k |
| Geometric Asian MC vs analytical | < 0.5% relative error, N=50k |
| Barrier knock-in + knock-out = vanilla | within 3·SE |
| Antithetic variance ratio | Var(AV)/Var(naive) < 0.6 |
| Control variate SE ratio | SE(CV)/SE(naive) < 0.2 |
