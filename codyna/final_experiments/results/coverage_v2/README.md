# Coulomb Bias Diagnosis & Coverage Study v2

## Metadata

- **Case**: Coulomb (Dupont SDOF oscillator with unknown friction coefficient `mu` and viscous damping `B`)
- **Truth**: `mu = 0.5`, `B = 2.0` (active residual basis term `q` representing `qdot`), with fixed `A = 1.0`, `C = 0.3`, `D = 2.0`
- **Seeds**:
  - **Part 1 — Native record check**: Native CSV `dupont_sdof.csv` (`qddot_noise_std = 1.865676`), `fit_seed = 0`
  - **Part 1 — Variant (i) `renoise_all`**: 10 draws (`draw in 0..9`, `fit_seed = 0`); `qddot` noise `0.05 * std(clean_qddot) = 1.843437` via `default_rng(draw)`, `q` noise `0.01 * std(clean_q)` via `default_rng(draw + 10000)`, `qdot` noise `0.01 * std(clean_qdot)` via `default_rng(draw + 20000)`
  - **Part 1 — Variant (ii) `vary_fit_seed`**: 10 draws (`fit_seed in 0..9`) on the fixed native CSV noise realization
  - **Part 1 — Variant (iii) `mapper_window`**: 10 draws (`draw in 0..9`, `fit_seed = 0`, `qddot` re-noised via `default_rng(draw)`), comparing pipeline-default mapper window (`4000` steps) vs training window (`train_idx = 3200` steps)
  - **Part 2 & 3 — Coverage study v2 (`draws.csv`, `summary.csv`)**: `N = 30` independent observation-noise draws (`seed in 0..29`, `fit_seed = 0`, `qddot` noise SD `0.05 * std(clean_qddot) = 1.8434372676236128` via `np.random.default_rng(seed)`), with `K = 20` Forward Filtering Backward Sampling (FFBS) smoother posterior trajectories per draw (`rng_seed = 100000 + seed * 100 + fit_seed`)
- **Scoring Window**: Clean trajectory of `4000` timesteps (`dt = 0.005 s`, `T = 20.0 s`). SVI trains on the first `80%` (`train_idx = 3200` timesteps, `1500` AdamW iterations). `mdl_id.infer(..., smooth=True)`, FFBS trajectory sampling, and `MappingModel.fit_partitioned(...)` run on the full `4000`-step record (matching the release pipeline; Part 1 Variant (iii) additionally tests restricting the mapper to `[:3200]`).
- **Target**:
  1. Diagnose whether the `-12.6%` downward bias on `mu` (`0.4369` vs `0.5`) in `codyna/final_experiments/coverage_study.py` is a harness artifact or intrinsic to the unknown-`mu` CoDyna pipeline, and reconcile it with the paper's "within 6%" claim (`0.471 ± 0.006`).
  2. Evaluate four per-draw estimators for `mu` and `B`:
     - `plain_raw`: unmodified CoDyna `MappingModel.fit_partitioned` posterior on smoother mean (`sigma_delta = 1`, `n_eff = T = 4000`),
     - `plain_cal`: plain posterior mean with `posterior_sd` calibrated via empirical normalized residual SD `sigma_delta_norm` and autocorrelation effective sample size `n_eff = T / tau_int` (Geyer Initial Positive Sequence on weighted mapper residuals), recomputed via `codyna.model.map.bayesian_linear_refit`,
     - `pooled_raw`: `K = 20` FFBS smoother-posterior trajectories refitted with CoDyna's `MappingModel.fit_partitioned` (conditional on the selected primitive family) and pooled by Rubin's rule (`mean` = mean of means, `var = mean_within + (1 + 1/K) * between`) using raw within-draw variance,
     - `pooled_cal`: same `K = 20` Rubin-pooled estimator using `(sigma_delta, n_eff)`-calibrated within-draw variance.
- **Source Artifacts**:
  - Diagnosis script: `codyna/final_experiments/coulomb_diagnosis_v2.py`
  - Coverage v2 script: `codyna/final_experiments/coverage_study_v2.py` (reusing `codyna/final_experiments/coverage_study.py` and `codyna/final_experiments/fresh_noise_coefficients.py`)
  - Compiled CoDyna pipeline: `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py`
  - CoDyna library: `codyna` (`InferenceModel`, `Decoder`, `SquareRootKalmanFilterSmoother`, `ComponentLibrary`, `MappingModel.fit_partitioned`, `bayesian_linear_refit`)
  - Native dataset: `codyna/experiments/datasets/dupont_sdof.csv`

## Output Files

- `diagnosis_native.json`: Unmodified native-record (`seed=0`) fit, bias decomposition (`clean_X`/`smooth_X` × `clean_y`/`smooth_y`/`raw_noisy_y`), smoother diagnostics, and residual calibration check.
- `diagnosis_variants.csv`: 40 rows covering the 3 diagnostic variants (`10` draws each; `mapper_window` logs both `mapper_full_4000` and `mapper_train_3200`).
- `diagnosis_summary.csv`: Per-variant mean, bias, relative bias, empirical SD, and mean reported posterior SD for `mu` and `B`.
- `draws.csv`: 240 rows (`30` noise draws × `4` estimators × `2` coefficients), all `240/240` `status=ok`, `k_ok=20` for pooled estimators, support `q` recovered in `30/30` draws.
- `summary.csv`: 8 rows (`4` estimators × `2` coefficients) reporting bias, empirical SD, mean/median posterior SD, `empirical_sd / mean_posterior_sd`, 2-SD coverage, within/between SDs, `sigma_delta_norm`, `tau_int`, and `n_eff`.

---

## Part 1: Coulomb Bias Diagnosis

### Native Dataset Record (`dupont_sdof.csv`, `fit_seed = 0`)

- **Unmodified pipeline (full 4000 window)**: `mu = 0.472591 ± 0.042138` (`-5.48%` vs `0.5`), `B = 1.991879 ± 0.048464` (`-0.41%` vs `2.0`), `residual_sigma2 = 3.6338`, `loss_final = 17816.68`.
- **Training window (`[:3200]`) on native**: `mu = 0.473609 ± 0.044021` (`-5.28%`), `B = 2.006648 ± 0.054183` (`+0.33%`).
- **Bias decomposition on native (`fit_seed = 0`)**:
  - `clean_X_clean_y` (`phi(x_true), qdot_true -> eta_total_true`): `mu = 0.500000`, `B = 2.000000`
  - `clean_X_raw_noisy_y` (`phi(x_true), qdot_true -> tau - A*qddot_meas`): `mu = 0.508077`, `B = 1.992597`
  - `clean_X_smooth_y` (`phi(x_true), qdot_true -> eta_tot_smooth`): `mu = 0.486856`, `B = 2.007090`
  - `smooth_X_clean_y` (`phi(z_smooth), qdot_smooth -> eta_total_true`): `mu = 0.472421`, `B = 1.994437`
  - `smooth_X_smooth_y` (exact mapper fit): `mu = 0.472591`, `B = 1.991879`
- **Smoother diagnostics on native**: `sign(qdot)` mismatch fraction `2.375%`, `corr(phi_hat, phi_true) = 0.9597`, `qdot_rmse = 0.4491`, `qddot_rmse = 1.0568`, `eta_tot_rmse = 1.0504`.

### Three Diagnostic Variants (`10` Draws Each)

| Variant | Description | `mu` mean | `mu` bias (%) | `mu` emp SD | `B` mean | `B` bias (%) | `B` emp SD |
|---|---|---:|---:|---:|---:|---:|---:|
| `renoise_all` | Re-noise `q`, `qdot`, `qddot` consistently (`0..9`, `fit_seed=0`) | 0.431816 | -0.068184 (-13.64%) | 0.015941 | 1.997002 | -0.002998 (-0.15%) | 0.014894 |
| `vary_fit_seed` | Fixed native noise, vary `fit_seed` (`0..9`) | 0.463789 | -0.036211 (-7.24%) | 0.007352 | 1.987938 | -0.012062 (-0.60%) | 0.002021 |
| `mapper_full_4000` | Pipeline default mapper window (`4000` steps, `0..9`) | 0.431816 | -0.068184 (-13.64%) | 0.015941 | 1.997002 | -0.002998 (-0.15%) | 0.014894 |
| `mapper_train_3200` | Training-window mapper (`3200` steps, `0..9`) | 0.434319 | -0.065681 (-13.14%) | 0.014345 | 2.032382 | +0.032382 (+1.62%) | 0.013175 |

(`vary_fit_seed` over `fit_seed = 0..4`, `n = 5`, gives `mu = 0.465347 ± 0.008337` (`-6.93%`) and `B = 1.988463 ± 0.002503`.)

### Diagnosis Conclusion

**The downward bias on `mu` is intrinsic to the unknown-`mu` CoDyna identification+mapping pipeline, not a harness artifact.**

1. `renoise_all` is **bit-for-bit identical** to `mapper_full_4000`: `dupont_unknown_mu.py` observes only `y_meas_id = [qddot_meas, tau_meas - A*qddot_meas]` and never uses `q_meas` or `qdot_meas`.
2. Changing the mapper window (`4000` vs `3200`) shifts `mu` by only `+0.0025` (still `-13.1%`).
3. Even on the fixed native CSV across 10 `fit_seed`s (`vary_fit_seed`), `mu` is biased downward (`0.4638`, `-7.24%`).
4. **Why the paper claimed within 6% (`0.471 ± 0.006`)**: the paper repeated fits over `fit_seed`s on the single archived native record (`dupont_sdof.csv`), which sits `+2.0` empirical SDs above the 30-draw fresh-noise mean (`0.4369 ± 0.0177`; raw noisy OLS on native is `0.5081`, partially offsetting the intrinsic attenuation).
5. **Physical/statistical mechanism**: because only noisy `qddot` is observed (`R_qddot = 10 * sigma^2`, diagonal `R` omitting `-A * sigma^2` cross-covariance, independent Matérn-5/2 and Matérn-1/2 priors), the smoother both blurs the step-discontinuous Coulomb force `eta_tot` and accumulates random-walk drift in unobserved `qdot`, causing `sign(qdot)` errors near zero-crossings and errors-in-variables attenuation on `mu`.

---

## Part 2 & 3: Coverage Study v2 (`N = 30`, `K = 20`)

All `30/30` draws completed cleanly (`k_ok = 20/20`, support `q` recovered on every draw).

| Estimator | Coeff | Truth | Mean | Bias (%) | Empirical SD | Mean Post SD | Emp / Rep | 2-SD Coverage | Within SD | Between SD | `sigma_delta` | `n_eff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `plain_raw` | `mu` | 0.5 | 0.436869 | -0.063131 (-12.63%) | 0.017719 | 0.042196 | 0.4199 | 26/30 (86.7%) | 0.042196 | 0.000000 | 0.1288 | 141.1 |
| `plain_cal` | `mu` | 0.5 | 0.436869 | -0.063131 (-12.63%) | 0.017719 | 0.034618 | 0.5119 | 19/30 (63.3%) | 0.034618 | 0.000000 | 0.1288 | 141.1 |
| `pooled_raw` | `mu` | 0.5 | 0.413460 | -0.086540 (-17.31%) | 0.012996 | 0.055596 | 0.2338 | 28/30 (93.3%) | 0.042122 | 0.035187 | 0.1707 | 42.8 |
| `pooled_cal` | `mu` | 0.5 | 0.413460 | -0.086540 (-17.31%) | 0.012996 | 0.098273 | 0.1322 | 30/30 (100.0%) | 0.091275 | 0.035187 | 0.1707 | 42.8 |
| `plain_raw` | `B` | 2.0 | 1.996620 | -0.003380 (-0.17%) | 0.014818 | 0.048155 | 0.3077 | 30/30 (100.0%) | 0.048155 | 0.000000 | 0.1288 | 141.1 |
| `plain_cal` | `B` | 2.0 | 1.996620 | -0.003380 (-0.17%) | 0.014818 | 0.039405 | 0.3760 | 30/30 (100.0%) | 0.039405 | 0.000000 | 0.1288 | 141.1 |
| `pooled_raw` | `B` | 2.0 | 1.993163 | -0.006837 (-0.34%) | 0.022138 | 0.083693 | 0.2645 | 30/30 (100.0%) | 0.048116 | 0.066287 | 0.1707 | 42.8 |
| `pooled_cal` | `B` | 2.0 | 1.993163 | -0.006837 (-0.34%) | 0.022138 | 0.124719 | 0.1775 | 30/30 (100.0%) | 0.104125 | 0.066287 | 0.1707 | 42.8 |

### Calibration Takeaways

- **`plain_cal` (`sigma_delta` + `n_eff`)**: replacing CoDyna's hardcoded `sigma_delta = 1` with empirical `sigma_delta_norm ≈ 0.129` deflates SD, while autocorrelation `tau_int ≈ 43.2` (`n_eff ≈ 141.1` out of `4000`) inflates SD, yielding net tighter, data-adaptive intervals (`emp/rep` moves closer to `1`: `0.420 -> 0.512` for `mu`, `0.308 -> 0.376` for `B`). Because the `-12.6%` `mu` bias is intrinsic, tightening `mu` SD exposes the bias and drops 2-SD coverage from `26/30` (`86.7%`) to `19/30` (`63.3%`).
- **`pooled_raw` / `pooled_cal` (`K = 20` FFBS + Rubin pooling)**: sampling full trajectories from the smoother posterior does **not** remove the intrinsic `mu` bias—it worsens attenuation (`-12.6% -> -17.3%`) because individual FFBS draws inject unobserved-`qdot` smoothing uncertainty (`std(qdot_smooth) ~ 0.8–1.6`) into the discontinuous `sign(qdot)` basis. Rubin pooling inflates the reported posterior SD (`0.056` raw / `0.098` cal for `mu`; `0.084` raw / `0.125` cal for `B`), reaching `30/30` (`100%`) 2-SD coverage for `pooled_cal` at the expense of conservative intervals (`emp/rep = 0.132` for `mu`, `0.178` for `B`), largely because `R_qddot = 10 * sigma^2` inflates unobserved-`qdot` posterior drift and residual `tau_int` (`43 -> 159`).

---

## Exact Commands to Reproduce

```bash
cd <repo-root>

# Part 1a: Native record diagnosis (dupont_sdof.csv, fit_seed=0)
uv run python \
  `codyna/final_experiments/coulomb_diagnosis_v2.py --mode native --out-dir codyna/final_experiments/results/coverage_v2

# Part 1b: 3 diagnostic variants (10 draws each)
uv run python \
  `codyna/final_experiments/coulomb_diagnosis_v2.py --mode variants --n-draws 10 --workers 6 --out-dir codyna/final_experiments/results/coverage_v2

# Part 2 & 3: Coverage study v2 (N=30 draws, K=20 FFBS smoother draws per refit)
uv run python \
  `codyna/final_experiments/coverage_study_v2.py --n-draws 30 --k-smoother-draws 20 --fit-seed 0 --workers 6 --out-dir codyna/final_experiments/results/coverage_v2
```
