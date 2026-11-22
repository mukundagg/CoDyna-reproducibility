# Coulomb Coverage Study

## Metadata

- **Case**: Coulomb (Dupont SDOF with unknown friction coefficient `mu` and viscous damping `B`)
- **Seeds**: `N = 30` independent Gaussian observation-noise draws on the clean acceleration channel (`x_true[:, 2]`) using `np.random.default_rng(seed)` for `seed in 0..29`, with noise scale `0.05 * std(clean_qddot) = 1.8434372676236128`. The SVI `InferenceModel` seed is held fixed at `fit_seed = 0` (and `MappingModel` uses its pipeline default).
- **Window**: Clean trajectory of `4000` timesteps (`dt = 0.005 s`, `T = 20.0 s`). SVI trains on the initial 80% split (`train_idx = 3200` timesteps, `1500` AdamW iterations); `mdl_id.infer(..., smooth=True)` and `MappingModel.fit_partitioned(...)` run over the full `4000`-step trajectory, matching the release pipeline.
- **Target**: Mapper posterior recovery and uncertainty calibration for `mu` (truth `0.5`) and `B` (truth `2.0`, active basis term `q` corresponding to `qdot`):
  - per-draw mapper posterior mean (`mean`),
  - reported marginal conditional posterior standard deviation (`posterior_sd`),
  - 2-SD coverage indicator (`within_2sd`: `|mean - truth| <= 2 * posterior_sd`),
  - spread calibration ratio (`empirical_sd_over_reported_sd`: sample SD of means across draws divided by mean reported `posterior_sd`).
- **Source**:
  - Script: `codyna/final_experiments/coverage_study.py`
  - Pipeline (compiled verbatim for load/fit blocks, via `codyna/final_experiments/fresh_noise_coefficients.py`): `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py` (`InferenceModel`, `Decoder`, `SquareRootKalmanFilterSmoother`, `ComponentLibrary` with `component_type="matern"`, and `MappingModel.fit_partitioned`)
  - Dataset: `codyna/experiments/datasets/dupont_sdof.csv`

## Output Files

- `coulomb_draws.csv`: 60 rows (30 seeds x 2 coefficients) with per-draw posterior mean, posterior SD, 2-SD bounds, `within_2sd`, `z_score`, realized noise SD, active support, final SVI loss, and wall time.
- `coulomb_summary.csv`: 2 rows (`mu`, `B`) summarizing all 30 draws.

## Summary Results (`N = 30`, seeds `0..29`)

All `30/30` fits completed with finite SVI losses and selected the true residual support `q` (`qdot`).

| Coefficient | Truth | Mean of means | Bias | Empirical SD | Mean posterior SD | Empirical SD / Reported SD | Within 2 SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| `mu` | 0.5 | 0.436869 | -0.063131 | 0.017719 | 0.042196 | 0.4199 | 26/30 (86.7%) |
| `B` | 2.0 | 1.996620 | -0.003380 | 0.014818 | 0.048155 | 0.3077 | 30/30 (100.0%) |

Non-covered draws for `mu` (outside `mean +/- 2 * posterior_sd`): seeds `2`, `7`, `10`, and `20` (all below `0.5` due to the negative bias `-0.0631`). For both coefficients, the across-draw empirical SD is smaller than the mean reported posterior SD (`empirical_sd / mean_posterior_sd = 0.420` for `mu`, `0.308` for `B`).

## Reproduce

```bash
cd <repo-root>
uv run python \
  `codyna/final_experiments/coverage_study.py --n-draws 30 --workers 5
```
