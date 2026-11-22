# Coulomb Stress Tests (Noise, Sensor Sparsity, and Library Misspecification)

- **Case**: Coulomb (Dupont SDOF) unknown-friction identification (`A = 1.0`, `B = 2.0`, `C = 0.3`, `D = 2.0`, `mu_true = 0.5`).
- **Seeds**: 5 seeds (`0, 1, 2, 3, 4`). Each seed `s` sets the fresh Gaussian acceleration noise stream `SeedSequence([20261122, 0, s])` and the `InferenceModel(rng_seed=s)` / NumPy / Python RNG seeds.
- **Window**: Full identification trajectory `N = 4,000` timesteps (`dt = 0.005 s`, `T = 20.0 s`). SVI hyperparameter training uses the initial 80% split (`train_idx = 3,200`, `0 <= t < 16.0 s`); RTS smoothing, latent NRMSE evaluation, and symbolic mapping use all `4,000` timesteps.
- **Target**:
  - Latent state trajectory `[q, qdot, qddot, eta_total]` where `eta_total = B * qdot + mu * |C * qddot + D| * sign(qdot)`. Latent NRMSE is computed with `codyna.utils.metrics(result_id_4, truth_id)` (`nrmse_state`, the mean per-dimension NRMSE across the 4 state channels, plus per-channel NRMSEs).
  - Symbolic coefficients `mu` (truth `0.5`) and `B` (truth `2.0`), reported as mean estimates, absolute errors (`|est - truth|`), relative errors (`|est - truth| / truth`), and total-force mapper reconstruction NRMSE against `eta_total_true`.
- **Source**:
  - Runner script: `codyna/final_experiments/stress_tests.py`
  - CoDyna library checkout: `` (Git commit `821aa9747839f68cbfbdd3d5a7a8e9a82065c33e`), using `InferenceModel`, `Decoder`, `SquareRootKalmanFilterSmoother`, `ComponentLibrary`, `MaternComponent`, `MappingModel`, `PredictionResult`, and `metrics` directly as in `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py`.
  - Input dataset: `codyna/experiments/datasets/dupont_sdof.csv` (SHA-256 `3aa4793ab0aa47671334d37ea311b8b957f4dcc631281de91fc66662deb07a36`).

## Sweep Design

1. **Noise sweep** (`noise_0.5x`, `noise_1x`, `noise_2x`, `noise_4x`): observation noise standard deviation on `qddot` scaled by `0.5x, 1x, 2x, 4x` of baseline `0.05 * std(clean_qddot)` (`1.843437`), with `keep_every = 1` and the specified partitioned mapper library.
2. **Sensor sparsity sweep** (`sparsity_1`, `sparsity_2`, `sparsity_4`, `sparsity_8`): at `1x` noise and specified library, keep every `1, 2, 4, 8` samples (`4000, 2000, 1000, 500` observed timesteps) and mask unobserved rows as `NaN` so `SquareRootKalmanFilterSmoother` predicts across gaps on the same `dt = 0.005 s` grid. `sparsity_1` shares the `noise_1x` baseline runs.
3. **Misspecified library** (`misspecified_no_sign`): paired on the `1x` noise, `keep_every = 1` smoothed latent posteriors, with the true Coulomb sign basis `|C * qddot + D| * sign(qdot)` removed (`MappingModel.fit(result_id_4)` instead of `fit_partitioned(..., phi_fn=dupont_phi_fn)`). Because `mu` is absent from the misspecified library, `mu_est` is recorded as `0.0` (`mu_in_library = False`, `mu_abs_err = 0.5`).

## Reproduce

```bash
cd <repo-root>
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run python \
  `codyna/final_experiments/stress_tests.py \
  --repo . \
  --out-dir codyna/final_experiments/results/stress_tests \
  --workers 7
```

## Results (`summary.csv`)

All 35 SVI+smoother runs and 5 paired misspecified-library mapper runs (40 replicate rows in `replicates.csv`) succeeded (`n_ok = 5/5` per condition) with finite SVI losses and 100% selection of the viscous term `q` (`qdot`). Seed 0 of `noise_1x` reproduces `codyna/final_experiments/results/fresh_noise/replicates.csv` draw 0 (`mu_est = 0.42199829274310263`, `loss_final = 17720.47206737952`).

| Sweep | Condition | `n_ok` | Latent NRMSE (mean ± sd) | `eta` NRMSE | `mu` est (mean ± sd) | `\|mu - 0.5\|` (mean ± sd) | `B` est (mean ± sd) | `\|B - 2.0\|` (mean ± sd) | Mapper `eta` NRMSE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| noise | `noise_0.5x` | 5/5 | 0.0743 ± 0.0131 | 0.0297 | 0.4723 ± 0.0037 | 0.0277 ± 0.0037 | 2.0034 ± 0.0097 | 0.0072 ± 0.0066 | 0.0712 ± 0.0073 |
| noise | `noise_1x` | 5/5 | 0.2156 ± 0.0226 | 0.0454 | 0.4274 ± 0.0062 | 0.0726 ± 0.0062 | 1.9996 ± 0.0185 | 0.0153 ± 0.0071 | 0.1453 ± 0.0110 |
| noise | `noise_2x` | 5/5 | 0.4102 ± 0.0258 | 0.0671 | 0.3755 ± 0.0037 | 0.1245 ± 0.0037 | 2.0041 ± 0.0357 | 0.0279 ± 0.0179 | 0.2261 ± 0.0071 |
| noise | `noise_4x` | 5/5 | 0.6259 ± 0.0409 | 0.0991 | 0.2934 ± 0.0502 | 0.2066 ± 0.0502 | 2.1690 ± 0.0592 | 0.1690 ± 0.0592 | 0.3289 ± 0.0375 |
| sparsity | `sparsity_1` | 5/5 | 0.2156 ± 0.0226 | 0.0454 | 0.4274 ± 0.0062 | 0.0726 ± 0.0062 | 1.9996 ± 0.0185 | 0.0153 ± 0.0071 | 0.1453 ± 0.0110 |
| sparsity | `sparsity_2` | 5/5 | 0.3113 ± 0.0209 | 0.0557 | 0.3991 ± 0.0052 | 0.1009 ± 0.0052 | 1.9908 ± 0.0396 | 0.0286 ± 0.0255 | 0.1886 ± 0.0093 |
| sparsity | `sparsity_4` | 5/5 | 0.4208 ± 0.0103 | 0.0682 | 0.3663 ± 0.0044 | 0.1337 ± 0.0044 | 1.9887 ± 0.0483 | 0.0389 ± 0.0245 | 0.2329 ± 0.0040 |
| sparsity | `sparsity_8` | 5/5 | 0.5392 ± 0.0256 | 0.0880 | 0.3288 ± 0.0116 | 0.1712 ± 0.0116 | 2.0599 ± 0.0383 | 0.0599 ± 0.0383 | 0.2733 ± 0.0155 |
| misspecified | `misspecified_no_sign` | 5/5 | 0.2156 ± 0.0226 | 0.0454 | 0.0000 (omitted) | 0.5000 ± 0.0000 | 2.3068 ± 0.0230 | 0.3068 ± 0.0230 | 0.2183 ± 0.0051 |
