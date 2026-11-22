# FitzHugh-Nagumo (FHN) and Duffing SDOF Coverage Study

## Repository Case Pipelines Check

Listing `codyna/final_experiments/prognosis_comparison/case_pipelines/*.py`:

- `allen_cahn_known_eps2_sparse.py`
- `allen_cahn_unknown_eps2_sparse.py`
- `burgers_dense.py`
- `burgers_sparse.py`
- `dupont_known_mu.py`
- `dupont_unknown_mu.py`
- `fitzhugh_nagumo.py`

There is no separate Duffing case pipeline under `case_pipelines/`. Accordingly:
- **FHN** compiles and executes the exact load/fit sections of `codyna/final_experiments/prognosis_comparison/case_pipelines/fitzhugh_nagumo.py` (via `codyna/final_experiments/fresh_noise_coefficients.py`).
- **Duffing** uses the repository simulator `codyna/experiments/datasets/simulation/duffing_sdof.py` (`m*q'' + c*q' + k*q + alpha*q^3 = f(t)`, `m=1.0`, `c=0.2`, `k=100.0`, `alpha=1000.0`, `eta=alpha*q^3`) directly with the `codyna` library (`SquareRootKalmanFilterSmoother`, `ComponentLibrary`, `Decoder`, `InferenceModel`, `MappingModel`), matching the SDOF identification/mapping conventions of the repository and paper Appendix E.

## Metadata

- **Cases**:
  1. **FHN (`fhn`)**: FitzHugh-Nagumo oscillator (`dv/dt = v - eta - w + I_ext`, `dw/dt = (v + a - b*w)/tau`, `a=0.7`, `b=0.8`, `tau=12.5`, unknown `eta = v^3 / 3`).
  2. **Duffing (`duffing`)**: Duffing SDOF oscillator (`m*a + c*v + k*q + eta = f(t)`, `m=1.0`, `c=0.2`, `k=100.0`, unknown `eta = alpha * q^3` with `alpha=1000.0`).
- **Seeds**:
  - `N = 30` independent Gaussian observation-noise draws using `np.random.default_rng(seed)` for `seed in 0..29` at each dataset's native noise level:
    - **FHN**: `0.01 * rms(id_v) = 0.013827618373743506` added to clean `id_v` (`codyna/experiments/datasets/simulation/fitzhugh_nagumo.py` line 215).
    - **Duffing**: `accel_noise_std = 0.05 * std(x_id_full[:, 2]) = 1.0682897792760757` added to clean `x_id[:, 2]` (`codyna/experiments/datasets/simulation/duffing_sdof.py` line 147).
  - Fixed `InferenceModel` SVI seed `fit_seed = 0` (and `MappingModel` seed `42`).
  - Parallelism: `workers = 3` (`N_jobs <= 3`).
- **Scoring / Identification Window**:
  - **FHN**: `N = 2001` timesteps (`dt = 0.1`, `T = 200.0`). SVI trains on the first 80% (`train_idx = 1600`, `500` AdamW iterations, `posterior_samples = 120`); `mdl_id.infer(..., smooth=True)` and `MappingModel.fit(..., per_partition=False)` run over all `2001` steps (matching `fitzhugh_nagumo.py`).
  - **Duffing**: `N = 4000` timesteps (`dt = 0.005 s`, `T = 20.0 s`, after 1000 warmup steps). SVI trains on the first 80% (`train_idx = 3200`, `1000` AdamW iterations, `posterior_samples = 120`, `H_id = [[0,0,1,0],[100,0.2,1,1]]`, `R_id = diag([record_sd^2, 1e-8])`); `mdl_id.infer(..., smooth=True)` and `MappingModel(state_indices=[0,1], eta_index=3, degree=3, min_degree=2, k_target=1, epochs=4000, warmup_epochs=800, lr_lam=5e-3, lam_init=5e-2, dual_update_every=25, eval_threshold=0.49, seed=42).fit(..., per_partition=False)` run over all `4000` steps.
- **Target**:
  - Identified mapper coefficient posterior mean (`mean`), reported marginal posterior SD (`posterior_sd`), bias (`mean_of_means - truth`), empirical SD across draws (`empirical_sd`, `ddof=1`), spread calibration ratio (`empirical_sd / mean_posterior_sd`), and 2-SD coverage (`|mean - truth| <= 2 * posterior_sd`):
    - **FHN**: `cubic` (active basis term `q^3`), truth `1/3 = 0.3333333333333333`.
    - **Duffing**: `alpha` (active basis term `q^3`), truth `1000.0`.
- **Source Artifacts**:
  - Runner script: `codyna/final_experiments/coverage_study_fhn_duffing.py` (templated on `codyna/final_experiments/coverage_study.py`)
  - Section compiler helper: `codyna/final_experiments/fresh_noise_coefficients.py`
  - FHN pipeline & dataset: `codyna/final_experiments/prognosis_comparison/case_pipelines/fitzhugh_nagumo.py`, `codyna/experiments/datasets/fitzhugh_nagumo_data_updated.csv`
  - Duffing simulator & library: `codyna/experiments/datasets/simulation/duffing_sdof.py`, `codyna/`

## Output Files

- `fhn_draws.csv`: 30 rows (seeds `0..29`) for FHN `cubic`.
- `duffing_draws.csv`: 30 rows (seeds `0..29`) for Duffing `alpha`.
- `summary.csv`: 2 rows (`fhn/cubic`, `duffing/alpha`) summarizing all 30 draws per case.
- `README.md`: this metadata and results summary.

## Summary Results (`N = 30`, seeds `0..29`, `fit_seed = 0`)

All `30/30` FHN fits and `30/30` Duffing fits completed with finite SVI losses and recovered the exact true cubic support `q^3`.

| Case | Coefficient | Truth | n_ok/n_draws | Mean of means | Bias | Empirical SD | Mean posterior SD | Empirical SD / Reported SD | Within 2 SD |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `fhn` | `cubic` (`q^3`) | 0.333333 | 30/30 | 0.333161 | -0.000172 | 0.000217 | 0.007286 | 0.0298 | 30/30 (100.0%) |
| `duffing` | `alpha` (`q^3`) | 1000.0 | 30/30 | 936.232890 | -63.767110 | 29.414406 | 18.994496 | 1.5486 | 2/30 (6.7%) |

Notes:
- **FHN**: Essentially unbiased (`-0.05%`), with draw-to-draw empirical SD (`0.000217`) roughly `33.6x` smaller than the mean reported conditional posterior SD (`0.007286`), yielding `100.0%` 2-SD coverage (`max |z| = 0.094`).
- **Duffing**: Exhibits both substantial negative attenuation bias (`-63.77`, `-6.38%`; all 30 draws below `1000.0`, range `828.64` to `975.14`) and under-dispersed reported posterior uncertainty relative to across-draw variability (`empirical_sd / mean_posterior_sd = 1.5486`), yielding `2/30 (6.7%)` 2-SD coverage (only seeds `22` and `23` cover `1000.0`).

## Exact Commands Run

```bash
cd <repo-root>

# 1. FHN coverage study (run first to completion; 451.9s wall time)
nohup uv run python \
  `codyna/final_experiments/coverage_study_fhn_duffing.py \
  --case fhn --n-draws 30 --fit-seed 0 --workers 3 \
  --out-dir codyna/final_experiments/results/coverage_fhn_duffing > codyna/final_experiments/results/coverage_fhn_duffing/fhn.log 2>&1 &

# 2. Duffing coverage study (run after FHN finished; 1079.5s wall time)
nohup uv run python \
  `codyna/final_experiments/coverage_study_fhn_duffing.py \
  --case duffing --n-draws 30 --fit-seed 0 --workers 3 \
  --out-dir codyna/final_experiments/results/coverage_fhn_duffing > codyna/final_experiments/results/coverage_fhn_duffing/duffing.log 2>&1 &
```
