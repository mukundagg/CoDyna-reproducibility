# Observation-Matched SINDy Baselines (Coulomb Acceleration-Only & FitzHugh-Nagumo Voltage-Only)

## Metadata

- **Cases & Targets**:
  1. **Coulomb (Dupont SDOF, unknown `mu` and `B`)**: `A * qddot + B * qdot + mu * |C * qddot + D| * sign(qdot) = tau(t)` with `A = 1.0`, `C = 0.3`, `D = 2.0`.
     - **Targets**: scalar coefficients `mu = 0.5` (`|C * qddot + D| * sign(qdot)`) and `B = 2.0` (`qdot`), and total latent residual force `eta_tot = tau - A * qddot = mu * |C * qddot + D| * sign(qdot) + B * qdot` (plus viscous residual `eta_visc = B * qdot`).
     - **Observed channels (matched to CoDyna & `Codyna_v3.tex` Section 9)**: ONLY noisy acceleration `qddot_meas` (`sigma = 0.05 * std(qddot)`) and noise-free applied forcing `tau`, plus initial conditions `(q(0), qdot(0))` matching CoDyna's `x0_id`. No `q` or `qdot` measurements and no true derivatives are supplied; `(q, qdot)` are reconstructed from the noisy acceleration record via cumulative trapezoidal integration.
  2. **FitzHugh-Nagumo (FHN)**: `dv/dt = v - eta(v) - w + I_ext`, `tau * dw/dt = v + a - b * w` with `a = 0.7`, `b = 0.8`, `tau = 12.5`, `I_ext = 0.5`.
     - **Targets**: cubic coefficient `c3 = 1/3` (`v^3`) and latent cubic term `eta(v) = c3 * v^3`.
     - **Observed channels (matched to CoDyna & `Codyna_v3.tex` Section 10)**: ONLY noisy voltage `v_meas` (`sigma = 0.01 * rms(v)`) and noise-free `I_ext`, plus known linear `w`-ODE and `w(0) = 0.0` matching CoDyna's `x0_id`. No true `dv/dt` or `w` trajectories are supplied; `w` is integrated from `v` (or GP-smoothed `v_gp`) via exponential-trapezoidal integration and `dv/dt` is avoided (weak form) or estimated from noisy `v_meas` (Savitzky-Golay / GP).
- **Seeds**: `N = 10` independent Gaussian observation-noise draws (`seed in 0..9`) generated via `np.random.default_rng(seed)` using the exact dataset generator noise scales (`0.05 * std(qddot)` on `qddot_meas` for Coulomb; `0.01 * rms(v)` on `v_meas` for FHN).
- **Windows & Scoring**:
  - **Training window**: first 80% of the identification trajectory (`train_idx = 3200` of `N = 4000`, `dt = 0.005 s`, `T = 20.0 s` for Coulomb; `train_idx = 1600` of `N = 2001`, `dt = 0.1`, `T = 200.0` for FHN).
  - **Primary scoring window**: held-out final 20% identification interval (`[train_idx:]`), scored on noise-free reference states using Paper Eq. (31) NRMSE (`||pred - truth||_2 / ||truth||_2`) imported directly from `codyna.final_experiments.prognosis_comparison.prognosis_runner._fixed_nrmse`. Full identification (`eta_nrmse_full`), shifted-regime prognosis (`eta_nrmse_prog`: chirp forcing for Coulomb, `I_ext` step `0.5 -> 0.2` for FHN), and Coulomb viscous residual (`eta_visc_nrmse_test`) NRMSE are also recorded.
- **Candidate Libraries & Sparse Regression**:
  - Coulomb (7 terms): `[|C*qddot + D|*sign(qdot), 1, q, qdot, q^2, q*qdot, qdot^2]` (matching `codyna/final_experiments/baselines_sindy.py` and `Codyna_v3.tex`).
  - FHN (5 terms): `[1, v, v^2, v^3, v^4]` (matching `fitzhugh_nagumo.py` and `Codyna_v3.tex`).
  - All methods use scale-invariant column-normalized STLSQ (`rel_threshold = 0.05`, ridge `alpha = 1e-6`).
- **Methods**:
  1. `weak_sindy`: Weak-form SINDy with compactly supported smooth test functions `psi(u) = (1 - u^2)^4` (`K = 81`, stride `10`, 312 subdomains for Coulomb integrating `tau - A * qddot_meas` and library columns evaluated on cumtrapz-reconstructed `(q_int, qdot_int, qddot_meas)`; `K = 31`, stride `5`, 314 subdomains for FHN integrating `dv/dt` by parts against `psi'` via `v_meas`).
  2. `e_sindy`: Ensemble SINDy (`100` bootstrap row resamples per seed, reporting inclusion probability, thresholded-bagging mean with inclusion threshold `0.5`, and bootstrap SD; cumtrapz `(q_int, qdot_int)` from `qddot_meas` on Coulomb; Savitzky-Golay `window=7, poly=3` derivative `dv/dt` on FHN).
  3. `gp_sindy`: GP-smoothed SINDy via `sklearn.gaussian_process.GaussianProcessRegressor` (`ConstantKernel * Matern(nu=2.5) + WhiteKernel`; overlapping blocks `block_len=500, pad=150`). On Coulomb, GP-smooths observed `qddot_meas` to `qddot_gp` and integrates `qddot_gp` via cumulative trapezoid from `(q(0), qdot(0))` to `(q_gp, qdot_gp)`; on FHN, GP-smooths observed `v_meas` to `(v_gp, vdot_gp = d(v_gp)/dt)` and integrates the known linear `w`-ODE.
- **Source Script & Library Provenance**:
  - Source script: `codyna/final_experiments/baselines_sindy_accel.py`
  - `codyna` library components used:
    - `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py` (compiled data-loading block via `codyna/final_experiments/fresh_noise_coefficients.py`)
    - `codyna/final_experiments/prognosis_comparison/case_pipelines/fitzhugh_nagumo.py` (compiled data-loading block via `codyna/final_experiments/fresh_noise_coefficients.py`)
    - `codyna/final_experiments/prognosis_comparison/prognosis_runner.py` (`_fixed_nrmse`)
  - Datasets:
    - `codyna/experiments/datasets/dupont_sdof.csv`
    - `codyna/experiments/datasets/fitzhugh_nagumo_data_updated.csv`
  - Environment: NumPy `2.5.3`, SciPy `1.18.1`, scikit-learn `1.9.1`.

## Output Files

- `replicates.csv`: 90 rows (`10 seeds x 3 methods x (2 Coulomb + 1 FHN coefficients)`) containing per-seed coefficient estimates, signed/absolute/relative errors, E-SINDy 100-bootstrap SD and per-term inclusion probabilities, active support, exact-support flag, latent-force NRMSE (test 20%, full, shifted prognosis, viscous residual), and wall time.
- `summary.csv`: 9 rows aggregated by `(case, method, coefficient)` across the 10 noise seeds.

## Summary Results (`N = 10` noise seeds, `0..9`)

When restricted to CoDyna's acceleration-only observation channel on Coulomb (`qddot_meas` with 5% noise and noise-free `tau`), cumulative integration of noisy acceleration introduces random-walk drift in reconstructed `(q, qdot)`, reducing exact support recovery from `10/10` (all-channel `codyna/final_experiments/results/baselines_sindy`) to `5/10` (`weak_sindy`) and `6/10` (`e_sindy`, `gp_sindy`) as spurious low-frequency polynomial terms (`1`, `q`, `q^2`, `q*qdot`) are selected to absorb integration drift. On FHN (which already used voltage-only observations in `baselines_sindy.py`), all three methods recover exact support `v^3` on `10/10` seeds.

| Case | Method | Coeff | Truth | Mean ± Emp. SD | Bias | MAE | Rel. Err. | Boot SD (E-SINDy) | Exact Sup. | `eta` NRMSE (Test 20%) | `eta` NRMSE (Prog.) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `coulomb` | `weak_sindy` | `mu` | 0.5000 | 0.49286 ± 0.01028 | -0.00714 | 0.00939 | 1.88% | — | 50% | 0.02264 ± 0.02940 | 0.06426 ± 0.08355 |
| `coulomb` | `weak_sindy` | `B` | 2.0000 | 1.98422 ± 0.05508 | -0.01578 | 0.02240 | 1.12% | — | 50% | 0.02264 ± 0.02940 | 0.06426 ± 0.08355 |
| `coulomb` | `e_sindy` | `mu` | 0.5000 | 0.46874 ± 0.01455 | -0.03126 | 0.03126 | 6.25% | 0.00663 | 60% | 0.02158 ± 0.02255 | 0.05433 ± 0.04946 |
| `coulomb` | `e_sindy` | `B` | 2.0000 | 2.00889 ± 0.03528 | +0.00889 | 0.02562 | 1.28% | 0.01848 | 60% | 0.02158 ± 0.02255 | 0.05433 ± 0.04946 |
| `coulomb` | `gp_sindy` | `mu` | 0.5000 | 0.45307 ± 0.00641 | -0.04693 | 0.04693 | 9.39% | — | 60% | 0.02926 ± 0.02608 | 0.08228 ± 0.07725 |
| `coulomb` | `gp_sindy` | `B` | 2.0000 | 2.01456 ± 0.05953 | +0.01456 | 0.04497 | 2.25% | — | 60% | 0.02926 ± 0.02608 | 0.08228 ± 0.07725 |
| `fhn` | `weak_sindy` | `c3` | 0.3333 | 0.33328 ± 0.00024 | -0.00006 | 0.00020 | 0.06% | — | 100% | 0.00060 ± 0.00040 | 0.00060 ± 0.00040 |
| `fhn` | `e_sindy` | `c3` | 0.3333 | 0.33318 ± 0.00021 | -0.00016 | 0.00020 | 0.06% | 0.00051 | 100% | 0.00061 ± 0.00047 | 0.00061 ± 0.00047 |
| `fhn` | `gp_sindy` | `c3` | 0.3333 | 0.33327 ± 0.00022 | -0.00006 | 0.00018 | 0.05% | — | 100% | 0.00053 ± 0.00038 | 0.00053 ± 0.00038 |

## Exact Command to Reproduce

```bash
cd <repo-root>
uv run python \
  `codyna/final_experiments/baselines_sindy_accel.py \
  --n-seeds 10 \
  --n-bootstrap 100 \
  --out-dir codyna/final_experiments/results/baselines_sindy_accel
```
