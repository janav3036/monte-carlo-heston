# Project 3 — Monte Carlo Pricing Engine for Exotic Options

## Strategic Context

This project extends Project 1 (Heston Calibration Engine) by adding a simulation-based pricing
dimension. Project 1 priced European options analytically via FFT. This project prices
path-dependent exotics that have no closed-form solution, using Monte Carlo under three
progressively richer models: GBM, Heston, and Bates (Heston + Merton jumps). The capstone
is a three-way model comparison calibrated to the same NIFTY data used in Project 1.

**What this demonstrates to adcoms:** simulation methodology depth, variance reduction
as mathematical technique (not just coding), and the ability to run a controlled model
comparison study. The variance reduction section is the research-grade contribution — it
shows the convergence rate analysis that separates genuine quant work from "run a loop and
take the mean."

**Repository name:** `mc-options-pricing`

---

## Mathematical Foundations

### 1. GBM Path Simulation (Baseline)

Under risk-neutral measure:

```
dS = r·S·dt + σ·S·dW
```

Log-Euler discretization (exact for GBM):

```
S(t + Δt) = S(t) · exp((r - σ²/2)·Δt + σ·√Δt·Z)
```

where Z ~ N(0,1). Use the log-Euler scheme always — never the naive Euler on S directly,
as it can produce negative prices and has worse convergence.

---

### 2. Heston Path Simulation

The Heston SDE system under risk-neutral measure:

```
dS(t) = r·S(t)·dt + √V(t)·S(t)·dW₁(t)
dV(t) = κ(θ - V(t))·dt + σ·√V(t)·dW₂(t)
```

with correlation:  `Corr(dW₁, dW₂) = ρ·dt`

Parameters:
- `v0`  — initial variance
- `kappa (κ)` — mean reversion speed of variance
- `theta (θ)` — long-run variance
- `sigma (σ)` — volatility of variance (vol of vol)
- `rho (ρ)` — correlation between asset and variance shocks
- `r`  — risk-free rate

**Correlated Brownian motion generation:**

Given two independent standard normals Z₁*, Z₂*:
```
Z₁ = Z₁*
Z₂ = ρ·Z₁* + √(1 - ρ²)·Z₂*
```

This is the Cholesky decomposition of the 2×2 correlation matrix.

**Discretization scheme — Truncated Euler:**

```
S(t+Δt) = S(t) · exp((r - V(t)/2)·Δt + √V(t)·√Δt·Z₁)
V(t+Δt) = max(0,  V(t) + κ(θ - V(t))·Δt + σ·√V(t)·√Δt·Z₂)
```

The `max(0, ...)` truncation on V prevents the variance process from going negative due to
discretization error. This is called the "truncated Euler" or "absorption" scheme.

Note: A more accurate scheme is the Quadratic-Exponential (QE) method by Andersen (2008),
which handles the non-central chi-squared transition distribution of V exactly. Implement
truncated Euler as the default; add QE as a stretch goal in a separate method and compare
the two at large Δt.

**Validation:** For European calls under the simulated Heston paths, prices must match the
FFT prices from `heston-calibration/` within 0.5% (relative error) at N=100,000 paths.
This is the primary correctness check for the entire simulation engine.

---

### 3. Merton Jump-Diffusion

The Merton (1976) model adds compound Poisson jumps to GBM:

```
dS = (r - λ·μ_J)·S·dt + σ·S·dW + S·(e^J - 1)·dN
```

where:
- `N(t)` — Poisson process with intensity λ (expected jumps per year)
- `J ~ N(μ_J, σ_J²)` — log-jump size (normally distributed)
- `μ_J = exp(μ_J + σ_J²/2) - 1` — mean percentage jump size (used in drift correction)
- The drift correction `- λ·μ_J` ensures the discounted stock price is a martingale

**Discretization:**

Over interval [t, t+Δt]:
1. Draw number of jumps: `n ~ Poisson(λ·Δt)`
2. Draw jump sizes: `J_i ~ N(μ_J, σ_J²)` for i = 1..n
3. Compound jump: `total_jump = Σ J_i`

```
S(t+Δt) = S(t) · exp((r - σ²/2 - λ·μ_J)·Δt + σ·√Δt·Z + total_jump)
```

Parameters: `sigma`, `lambda_`, `mu_j`, `sigma_j`, `r`

**Merton characteristic function (for FFT calibration cross-check):**

```
φ_Merton(u) = exp(i·u·(r - σ²/2 - λ·μ_J)·T - u²·σ²·T/2
               + λ·T·(exp(i·u·μ_J - u²·σ_J²/2) - 1))
```

Use this to calibrate Merton to NIFTY data via the same Carr-Madan FFT infrastructure from
Project 1 (`heston-calibration/models/characteristic_fn.py` pattern). Add a
`merton_cf.py` to this project's `calibration/` directory.

---

### 4. Bates Model

Bates (1996) combines Heston stochastic variance with Merton-style jumps:

```
dS(t) = (r - λ·μ_J)·S(t)·dt + √V(t)·S(t)·dW₁(t) + S(t)·(e^J - 1)·dN(t)
dV(t) = κ(θ - V(t))·dt + σ·√V(t)·dW₂(t)
```

Parameters are the union of Heston and Merton: `v0, κ, θ, σ, ρ, λ, μ_J, σ_J`

**Discretization:** combine Heston variance update with Merton jump on the asset:

```
V(t+Δt) = max(0,  V(t) + κ(θ - V(t))·Δt + σ·√V(t)·√Δt·Z₂)
S(t+Δt) = S(t) · exp((r - V(t)/2 - λ·μ_J)·Δt + √V(t)·√Δt·Z₁ + total_jump)
```

where Z₁, Z₂ are correlated as in Heston.

---

### 5. Variance Reduction Techniques

#### 5a. Antithetic Variates

For each batch of N paths using random draws Z, generate a mirror batch using -Z. Average
the payoff estimates across both batches:

```
f̂_AV = (1/2)(f̂(Z) + f̂(-Z))
```

Variance reduction: for monotone payoffs (European, Asian calls), Var(f̂_AV) ≤ Var(f̂)/2.
Asymptotically 2x variance reduction, requiring only 2x storage overhead.

Implementation: generate Z of shape (N, T) once; compute paths for Z and -Z; average
discounted payoffs across the two sets.

#### 5b. Control Variates

For arithmetic Asian calls (no closed form), use the geometric Asian call as control.

The geometric Asian call under GBM has an analytical formula. Under GBM with constant σ:
```
σ_geo = σ · √((2M+1)/(6(M+1)))
r_geo = (r - σ²/2)/2 + σ_geo²/2
G_analytical = BS_call(S0, K, T, r_geo, σ_geo)
```
where M is the number of monitoring dates and BS_call is the standard Black-Scholes formula.

The estimator:
```
f̂_CV = f̂_arithmetic_MC - β·(f̂_geometric_MC - G_analytical)
β = Cov(f_arithmetic_MC, f_geometric_MC) / Var(f_geometric_MC)
```

Estimate β from a pilot run (5,000 paths). This technique commonly achieves 10–50x variance
reduction for Asian options because geometric and arithmetic averages are highly correlated.

#### 5c. Stratified Sampling

Divide the [0,1] uniform space into N equal strata. Sample one uniform U per stratum,
then transform via the inverse normal CDF (scipy.special.ndtri or scipy.stats.norm.ppf).

For a single driving normal Z across all time steps, stratify the first time step's draw:
```
U_i ~ Uniform((i-1)/N, i/N) for i = 1..N
Z_i = Φ⁻¹(U_i)
```

This ensures uniform coverage of the distribution. Reduces variance for smooth payoffs.

#### 5d. Quasi-Monte Carlo (Sobol Sequences)

Replace pseudo-random normals with Sobol low-discrepancy sequences transformed to normals.

```python
from scipy.stats.qmc import Sobol
from scipy.stats import norm

sampler = Sobol(d=N_dims, scramble=True)
u = sampler.random(n=N_paths)        # shape (N_paths, N_dims), uniform [0,1]
z = norm.ppf(u)                       # shape (N_paths, N_dims), standard normal
```

where `N_dims = 2 * N_timesteps` for Heston (two correlated drivers per step).

Key constraint: Sobol sequences are base-2. N_paths must be a power of 2 (512, 1024, 2048...).
Always use `scramble=True` for variance estimation.

Convergence rate: standard MC is O(N^{-1/2}). Quasi-MC achieves approximately O(N^{-1})
for smooth integrands (lower effective dimension). The convergence section should demonstrate
this empirically by plotting log(RMSE) vs log(N) for both methods.

---

### 6. Exotic Option Payoffs

All payoffs are computed from the simulated price path `S` of shape (N_paths, N_timesteps).
Let S_T = S[:, -1] (terminal price) and K = strike, B = barrier level.

**European (for validation only):**
```
call_payoff = max(S_T - K, 0)
put_payoff  = max(K - S_T, 0)
```

**Asian (arithmetic average):**
```
A = mean(S, axis=1)                    # arithmetic average over monitoring dates
call_payoff = max(A - K, 0)
put_payoff  = max(K - A, 0)
```

**Asian (geometric average):**
```
G = exp(mean(log(S), axis=1))          # geometric average
call_payoff = max(G - K, 0)
put_payoff  = max(K - G, 0)
```

**Barrier — Down-and-Out Call:**
```
min_path = min(S, axis=1)
alive    = (min_path > B).astype(float)    # 1 if barrier never touched
call_payoff = alive * max(S_T - K, 0)
```

**Barrier — Up-and-Out Call:**
```
max_path = max(S, axis=1)
alive    = (max_path < B).astype(float)
call_payoff = alive * max(S_T - K, 0)
```

**Barrier — Down-and-In Call** (knock-in is complement of knock-out):
```
knocked_in = (min_path <= B).astype(float)
call_payoff = knocked_in * max(S_T - K, 0)
```

Verification: Down-and-Out + Down-and-In = Vanilla European. Use this as a
unit test for all barrier implementations.

**Lookback — Fixed Strike Call:**
```
call_payoff = max(max(S, axis=1) - K, 0)
```

**Lookback — Floating Strike Call:**
```
call_payoff = max(S_T - min(S, axis=1), 0)
```

All prices are discounted: `price = exp(-r·T) · mean(payoffs)`

Standard error: `SE = std(payoffs) / sqrt(N_paths)`
95% CI: `price ± 1.96 · SE`

---

## Project Structure

```
mc-options-pricing/
├── models/
│   ├── gbm.py                       # GBM path simulation
│   ├── heston_mc.py                 # Heston simulation (truncated Euler + QE stretch)
│   ├── merton_mc.py                 # Merton jump-diffusion simulation
│   └── bates_mc.py                  # Bates model simulation
├── payoffs/
│   ├── european.py                  # European call/put (validation only)
│   ├── asian.py                     # arithmetic + geometric Asian
│   ├── barrier.py                   # up-out, down-out, up-in, down-in
│   └── lookback.py                  # fixed strike + floating strike
├── variance_reduction/
│   ├── antithetic.py                # antithetic variates wrapper
│   ├── control_variates.py          # geometric Asian as control for arithmetic Asian
│   ├── stratified.py                # stratified sampling
│   └── quasi_mc.py                  # Sobol sequence generator
├── calibration/
│   ├── merton_cf.py                 # Merton characteristic function
│   ├── merton_calibrate.py          # calibrate Merton to NIFTY data
│   ├── bates_cf.py                  # Bates characteristic function
│   ├── bates_calibrate.py           # calibrate Bates to NIFTY data
│   └── model_comparison.py          # BS vs Heston vs Merton vs Bates RMSE table
├── analysis/
│   ├── convergence.py               # convergence rate: log(RMSE) vs log(N)
│   ├── variance_comparison.py       # std error across all VR methods
│   └── exotic_pricing_table.py      # price all exotics under all models
├── tests/
│   ├── test_european_validation.py  # MC European vs Heston FFT
│   ├── test_barrier_parity.py       # knock-in + knock-out = vanilla
│   ├── test_put_call_parity.py      # European put-call parity
│   └── test_asian_control.py        # geometric Asian MC vs analytical
├── notebooks/
│   └── 01_mc_walkthrough.ipynb      # end-to-end teaching artifact
└── README.md
```

---

## Build Order

Build strictly in this sequence. Each step has a validation gate before proceeding.

### Step 1 — `models/gbm.py`

Function signature:
```python
def simulate_gbm(S0, r, sigma, T, N_paths, N_steps, seed=None) -> np.ndarray:
    """
    Returns array of shape (N_paths, N_steps+1).
    Column 0 is S0 (repeated). Uses log-Euler scheme.
    """
```

Validation gate: price European call with these paths; compare to Black-Scholes formula.
Must match within 1% at N_paths=50,000.

---

### Step 2 — `payoffs/european.py`

```python
def european_call(paths, K, r, T) -> tuple[float, float]:
    """Returns (price, standard_error)."""

def european_put(paths, K, r, T) -> tuple[float, float]:
    """Returns (price, standard_error)."""
```

Validation gate: put-call parity: `call - put = S0 - K·exp(-r·T)`

---

### Step 3 — `models/heston_mc.py`

```python
def simulate_heston(S0, r, v0, kappa, theta, sigma, rho, T,
                    N_paths, N_steps, seed=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (S_paths, V_paths), both shape (N_paths, N_steps+1).
    Uses truncated Euler scheme.
    Cholesky: Z2 = rho*Z1_star + sqrt(1-rho^2)*Z2_star
    """
```

Validation gate: price European call under Heston MC; import the FFT pricer from
`heston-calibration/models/heston_fft.py` and compare. Must agree within 0.5% at
N_paths=100,000 using a set of known Heston parameters.

Suggested test parameters:
```
S0=100, K=100, T=1.0, r=0.05,
v0=0.04, kappa=2.0, theta=0.04, sigma=0.3, rho=-0.7
```

---

### Step 4 — `payoffs/asian.py`

```python
def asian_call_arithmetic(paths, K, r, T,
                           monitoring_indices=None) -> tuple[float, float]:
    """
    monitoring_indices: list of column indices to average over.
    If None, use all time steps.
    """

def asian_call_geometric(paths, K, r, T,
                          monitoring_indices=None) -> tuple[float, float]:

def asian_put_arithmetic(paths, K, r, T, monitoring_indices=None) -> tuple[float, float]:
def asian_put_geometric(paths, K, r, T, monitoring_indices=None) -> tuple[float, float]:
```

Validation gate: geometric Asian MC price under GBM must match the analytical formula
within 0.5% at N_paths=50,000.

Analytical geometric Asian call under GBM (constant σ, continuous monitoring limit):
```python
def geometric_asian_analytical(S0, K, r, sigma, T):
    sigma_geo = sigma / np.sqrt(3)
    r_geo = (r - sigma**2/2) / 2 + sigma_geo**2 / 2
    # then apply BS formula with r_geo, sigma_geo
```

---

### Step 5 — `payoffs/barrier.py`

```python
def barrier_down_out_call(paths, K, B, r, T) -> tuple[float, float]:
def barrier_up_out_call(paths, K, B, r, T) -> tuple[float, float]:
def barrier_down_in_call(paths, K, B, r, T) -> tuple[float, float]:
def barrier_up_in_call(paths, K, B, r, T) -> tuple[float, float]:
```

Validation gate: `barrier_down_out_call + barrier_down_in_call` must equal
`european_call` within simulation noise (2 standard errors).

---

### Step 6 — `payoffs/lookback.py`

```python
def lookback_fixed_strike_call(paths, K, r, T) -> tuple[float, float]:
def lookback_floating_strike_call(paths, r, T) -> tuple[float, float]:
```

No closed-form for Heston lookbacks; validate under GBM against the analytical formula
(Conze-Viswanathan 1991).

---

### Step 7 — `variance_reduction/antithetic.py`

```python
def simulate_heston_antithetic(S0, r, v0, kappa, theta, sigma, rho, T,
                                N_paths, N_steps, seed=None
                                ) -> tuple[np.ndarray, np.ndarray]:
    """
    Generates N_paths paths using Z and N_paths paths using -Z.
    Returns concatenated (S_paths, V_paths) of shape (2*N_paths, N_steps+1).
    Caller averages payoffs across pairs: mean of payoff[i] and payoff[i+N_paths].
    """
```

Validation gate: compute European call variance with and without antithetic variates.
Show Var(AV) / Var(naive) is less than 0.6.

---

### Step 8 — `variance_reduction/control_variates.py`

```python
def asian_cv_price(S0, K, r, sigma, T, N_paths, N_steps,
                   pilot_size=5000, seed=None) -> tuple[float, float]:
    """
    Prices arithmetic Asian call using geometric Asian as control variate.
    1. Run pilot (pilot_size paths) to estimate beta.
    2. Run full (N_paths paths) and apply CV correction.
    Returns (price, standard_error).
    """

def geometric_asian_analytical(S0, K, r, sigma, T, N_steps) -> float:
    """
    Closed-form geometric Asian call price under GBM.
    Uses discrete monitoring correction.
    """
```

Validation gate: show that SE(CV) / SE(naive) < 0.2 (i.e., 25x+ variance reduction).

---

### Step 9 — `variance_reduction/quasi_mc.py`

```python
def get_sobol_normals(N_paths, N_dims, scramble=True, seed=None) -> np.ndarray:
    """
    Returns array of shape (N_paths, N_dims) of standard normals
    generated from scrambled Sobol sequences.
    N_paths must be a power of 2.
    """

def simulate_heston_qmc(S0, r, v0, kappa, theta, sigma, rho, T,
                         N_paths, N_steps, seed=None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Heston simulation using Sobol normals instead of pseudo-random."""
```

---

### Step 10 — `variance_reduction/stratified.py`

```python
def get_stratified_normals(N_paths, seed=None) -> np.ndarray:
    """
    Returns (N_paths,) array of normals via stratified sampling.
    Stratifies the first dimension only (practical approximation).
    """
```

---

### Step 11 — `models/merton_mc.py`

```python
def simulate_merton(S0, r, sigma, lambda_, mu_j, sigma_j, T,
                    N_paths, N_steps, seed=None) -> np.ndarray:
    """
    Returns S_paths of shape (N_paths, N_steps+1).
    At each step: draw Poisson(lambda_*dt) jumps, sum log-normal jump sizes.
    """
```

Validation gate: for λ=0 (no jumps), prices must match GBM European prices.
For European calls with λ > 0, compare to the Merton analytical formula
(sum of weighted BS prices across Poisson-weighted number of jumps):

```python
def merton_european_call_analytical(S0, K, T, r, sigma, lambda_, mu_j, sigma_j,
                                     n_terms=50) -> float:
    """
    Merton (1976) closed-form: infinite series, truncated at n_terms.
    price = sum_{n=0}^{inf} P(N=n) * BS(sigma_n, r_n)
    where P(N=n) = exp(-lambda_*T)(lambda_*T)^n/n!
    sigma_n^2 = sigma^2 + n*sigma_j^2/T
    r_n = r - lambda_*mu_J + n*(mu_j + sigma_j^2/2)/T
    """
```

Include this analytical formula in `calibration/merton_cf.py` as cross-check.

---

### Step 12 — `models/bates_mc.py`

```python
def simulate_bates(S0, r, v0, kappa, theta, sigma, rho,
                   lambda_, mu_j, sigma_j, T,
                   N_paths, N_steps, seed=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (S_paths, V_paths), shape (N_paths, N_steps+1).
    Combines Heston variance update with Merton jump on asset.
    """
```

---

### Step 13 — `calibration/merton_cf.py` and `calibration/merton_calibrate.py`

Merton characteristic function (for FFT calibration):
```
φ(u) = exp(iu·(r - σ²/2 - λ·μ_J)·T
           - u²·σ²·T/2
           + λ·T·(exp(iu·μ_J - u²·σ_J²/2) - 1))
```

`merton_calibrate.py`: use the same Carr-Madan FFT pipeline structure from Project 1.
Load NIFTY options data (from `heston-calibration/data/` or re-download).
Calibrate: σ, λ, μ_J, σ_J against market implied vols.
Bounds: σ ∈ (0.01, 1.0), λ ∈ (0, 10), μ_J ∈ (-0.5, 0.1), σ_J ∈ (0.01, 0.5)

---

### Step 14 — `calibration/bates_cf.py` and `calibration/bates_calibrate.py`

Bates characteristic function:
```
φ_Bates(u) = φ_Heston(u) · exp(λ·T·(exp(iu·μ_J - u²·σ_J²/2) - 1) - iu·λ·μ_J·T)
```

where φ_Heston is the Heston CF from `heston-calibration/models/characteristic_fn.py`.
Import it directly — do not rewrite it.

Parameter bounds: union of Heston bounds + Merton bounds.
Initial guess: warm-start from calibrated Heston + μ_J=-0.05, σ_J=0.1, λ=1.0

---

### Step 15 — `calibration/model_comparison.py`

Produce a comparison table of RMSE against market IVs for:
- Black-Scholes
- Heston (import calibrated params from Project 1)
- Merton (calibrated in Step 13)
- Bates (calibrated in Step 14)

Break RMSE down by moneyness bucket (deep ITM, near ATM, OTM, deep OTM) and by
maturity. This is the primary empirical result of the project.

---

### Step 16 — `analysis/convergence.py`

For each variance reduction method (naive, antithetic, QMC, stratified, CV), compute the
Asian call price at N = [128, 256, 512, 1024, 2048, 4096, 8192, 16384] paths.
At each N, run 20 independent replications and compute the RMSE against a high-precision
benchmark (N=500,000 naive MC).

Plot: log(RMSE) vs log(N) for each method.
Expected slopes: naive ≈ -0.5 (O(N^{-1/2})), QMC ≈ -0.8 to -1.0, CV ≈ -0.5 but much
lower intercept. This is the central research finding of the project.

---

### Step 17 — `analysis/variance_comparison.py`

At a fixed N=10,000 paths, for the arithmetic Asian call under GBM:
- Naive MC: report price ± SE
- Antithetic: report price ± SE
- Control variate (geometric): report price ± SE
- Stratified: report price ± SE
- QMC (Sobol): report price ± SE

Produce a table showing SE reduction factor vs naive for each method.

---

### Step 18 — `analysis/exotic_pricing_table.py`

Price the following under all four models (GBM, Heston, Merton, Bates) using
calibrated parameters from NIFTY data. Use N=100,000 paths. Report price ± 2·SE.

Options (all with S0=NIFTY_spot, T=30 days, r=Indian risk-free rate):
- European call at 100%, 95%, 105% moneyness
- Asian arithmetic call (daily monitoring, 21 days)
- Down-and-out call (barrier at 90% of spot)
- Up-and-out call (barrier at 110% of spot)
- Lookback fixed-strike call

---

## Tests

### `tests/test_european_validation.py`
- GBM European call MC vs Black-Scholes: assert relative error < 1% at N=50k
- Heston European call MC vs FFT price: assert relative error < 0.5% at N=100k
- European put-call parity: assert |call - put - (S0 - K·exp(-rT))| < 2·SE

### `tests/test_barrier_parity.py`
- Down-and-out call + Down-and-in call = European call: assert within 3·SE
- Up-and-out call + Up-and-in call = European call: assert within 3·SE

### `tests/test_put_call_parity.py`
- Asian call minus Asian put (arithmetic) ≠ simple parity (test that it doesn't
  accidentally equal European parity, which would indicate a payoff bug)

### `tests/test_asian_control.py`
- Geometric Asian MC under GBM vs analytical: assert relative error < 0.3% at N=50k
- CV estimator vs naive (same seed): assert CV has lower variance

---

## Data Dependencies

- NIFTY options data: reuse from `heston-calibration/data/` directory.
  Do not re-download; import the `nse_loader.py` module directly.
- Calibrated Heston parameters: import from Project 1 calibration output.
  Structure the import so Project 3 can be run standalone if needed by
  hardcoding a set of fallback parameters in `calibration/model_comparison.py`.

---

## Deliverables

1. Public GitHub repo (`mc-options-pricing`) with clean README
2. `notebooks/01_mc_walkthrough.ipynb`: end-to-end walkthrough covering one exotic,
   one variance reduction method, and the convergence plot
3. Convergence rate plot (log-log) showing all five methods — this is the visual
   centerpiece of the project
4. Model comparison table: BS / Heston / Merton / Bates RMSE by moneyness bucket
5. Exotic pricing table under all four models with confidence intervals

---

## Timeline

| Week | Milestone |
|---|---|
| 1 | GBM + Heston simulation working and validated against FFT |
| 2 | All four payoff types implemented and tested |
| 3 | All four variance reduction methods implemented; convergence plot done |
| 4 | Merton and Bates simulation + calibration to NIFTY |
| 5 | Model comparison table, exotic pricing table, full analysis |
| 6 | Notebook, README, polish |

---

## Key Interview Talking Points This Project Enables

- "I implemented four variance reduction techniques and benchmarked their convergence
  rates empirically — quasi-MC achieved roughly O(N^{-0.9}) vs O(N^{-0.5}) for standard MC"
- "For arithmetic Asian options, the control variate estimator using geometric Asian
  as a control reduced standard error by 20x at fixed path count"
- "I extended my calibrated Heston model to Bates by adding Merton jumps and compared
  all four models against NIFTY market prices — Bates reduced RMSE by X% over Heston
  for near-expiry options"
- "The convergence plot is the clearest evidence that variance reduction matters:
  naive MC at N=16,384 has the same error as QMC at N=512"
