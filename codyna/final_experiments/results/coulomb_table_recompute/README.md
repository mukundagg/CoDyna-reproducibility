# Coulomb Friction (`tab:identification` & `tab:prognosis`) Recompute

## 1. Experiment Specification

- **Case:** Implicit Coulomb friction (Dupont SDOF oscillator), $A\ddot q + B\dot q + \mu|C\ddot q + D|\operatorname{sgn}(\dot q) = \tau(t)$, with $A=1$, $B=2$, $C=0.3$, $D=2$, true $\mu=0.5$.
  1. `unknown_mu_decoupled`: Unknown-$\mu$ identification using the **decoupled** linear measurement model of `Codyna_v3.tex` Eq. (`eq:dupont_H_unknown_mu`) and `dupont_unknown_mu.py`:
     $$\tilde{\mathbf{y}}_k = \begin{bmatrix}\ddot q_k^{\mathrm{meas}} \\ \tau_k - A\ddot q_k^{\mathrm{meas}}\end{bmatrix}, \quad \tilde{H} = \begin{bmatrix}0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1\end{bmatrix}, \quad \tilde{R} = \operatorname{diag}\!\bigl(10\max(\sigma_{\ddot q}, 10^{-6})^2,\; A^2\sigma_{\ddot q}^2 + 10^{-8}\bigr) = \operatorname{diag}(34.8075,\; 3.4807).$$
     Followed by the partitioned sparse Bayesian mapper (`MappingModel.fit_partitioned`, recovering $\hat\mu$, $\hat B$, and joint covariance $\Sigma_c$) and shifted-chirp prognosis with full augmented unscented transform (`dplr_ut_uq`, dimension 4) and 500-particle Monte Carlo.
  2. `known_mu`: Known-$\mu$ identification using the nonlinear UKF measurement model of `Codyna_v3.tex` Eq. (`eq:dupont_h_known_mu`), `ablation_runner.py` (`run_codyna_dupont`, `unknown_mu=False`), and `dupont_known_mu.py`:
     $$\tilde{\mathbf{y}}_k = \begin{bmatrix}\ddot q_k^{\mathrm{meas}} \\ \tau_k\end{bmatrix}, \quad h_{\mathrm{id}}(z_k) = \begin{bmatrix}\ddot q_k \\ A\ddot q_k + \eta_k + \mu|C\ddot q_k + D|\operatorname{sgn}(\dot q_k)\end{bmatrix}, \quad \tilde{R} = \operatorname{diag}(34.8075,\; 10^{-8}).$$
     Followed by the quadratic-library mapper (`MappingModel.fit`, degree 2, `use_kernel_basis=True`, `k_target=1`, recovering $\hat B$) and shifted-chirp prognosis (DPLR-UT and 500-particle MC).
- **Dataset:** `codyna/experiments/datasets/dupont_sdof.csv` ($N = 4{,}000$, $\Delta t = 0.005\text{ s}$, $T = 20\text{ s}$, realized acceleration noise $\sigma_{\ddot q} = 1.865676\text{ m/s}^2$, $\sigma_{\ddot q}^2 = 3.480748$, noise-free $\tau(t)$).
- **Seeds:** `0, 1, 2, 3, 4` (five SVI/inference and MC seeds on the same fixed noisy record; `InferenceModel(rank=8)`, 1,500 SVI iterations, Matérn regularities `[2, 0]`, $P_0 = 10^{-15} I_4$). Across-seed summaries report mean ± sample SD (`ddof=1`).
- **Windows:**
  - **Identification:** Hyperparameters trained on the first 80% (`0:3200`, $t \in [0, 16)\text{ s}$); smoother run on the full record (`0:4000`, $t \in [0, 20)\text{ s}$); scored on the final 20% (`3200:4000`, $t \in [16, 20)\text{ s}$, 800 steps).
  - **Mapping:** Fitted on the full smoothed trajectory (`0:4000`), matching `dupont_unknown_mu.py` and `dupont_known_mu.py`.
  - **Prognosis:** Full shifted-chirp horizon (`0:4000`, $t \in [0, 20)\text{ s}$, exact initial state $P^{\mathrm{prg}}_0 = 0$, $Q^{\mathrm{prg}} = 0$).
- **Targets:**
  - **Identification state:** $(q, \dot q, \ddot q)$, averaged equally across the three components.
  - **Identification latent $\eta$:**
    - `known_mu`: viscous force $\eta = B\dot q$ (state index 3 directly).
    - `unknown_mu_decoupled`: primary smoother output is total latent force $\eta_{\mathrm{tot}} = B\dot q + \mu|C\ddot q + D|\operatorname{sgn}(\dot q)$. For exact parity with `ablation_runner.py` (lines 1345–1368) and the other Coulomb rows of Table `tab:identification`, we also score:
      1. `eta_visc_ols`: post-hoc OLS-separated viscous residual $\hat\eta_{\mathrm{tot}} - \hat\mu_{\mathrm{OLS}}|C\hat{\ddot q}+D|\operatorname{sgn}(\hat{\dot q})$ vs. $B\dot q$ (note: `ablation_runner.py` L1347 uses true $B=2$ on the training window to fit $\hat\mu_{\mathrm{OLS}}$);
      2. `eta_visc_msep`: mapper-separated viscous residual $\hat\eta_{\mathrm{tot}} - \hat\mu_{\mathrm{mapper}}|C\hat{\ddot q}+D|\operatorname{sgn}(\hat{\dot q})$ vs. $B\dot q$ (no oracle $B$);
      3. `eta_map`: mapped viscous law $\hat B\hat{\dot q}$ vs. $B\dot q$.
  - **Identification CRPS:** Table `tab:identification` scores **latent $\eta$ Gaussian CRPS** on `3200:4000` (state CRPS is also logged in `replicates.csv`/`summary.csv`).
  - **Prognosis:** State $(q, \dot q, \ddot q)$ averaged equally and viscous latent $\eta = B\dot q$ against `prog_q, prog_qdot, prog_qddot, prog_eta`; State CRPS averages $(q, \dot q, \ddot q)$ using Gaussian marginals (DPLR-UT) and the empirical ensemble formula (`crps_ensemble`, 500 particles).
- **Normalisers:**
  - **Identification — `train-std` basis (`ablation_runner.py` L98–177, used by all Coulomb rows of Table `tab:identification`):** $\mathrm{RMSE}(\text{3200:4000}) / \mathrm{std}(x_{\mathrm{true}}[\text{:3200}])$, with denominators:
    $$\mathrm{std}(q[:3200]) = 11.416050, \quad \mathrm{std}(\dot q[:3200]) = 9.117174, \quad \mathrm{std}(\ddot q[:3200]) = 38.498844,$$
    $$\mathrm{std}(\eta_{\mathrm{visc}}[:3200]) = 18.234349, \quad \mathrm{std}(\eta_{\mathrm{tot}}[:3200]) = 22.315852.$$
  - **Identification — Eq. (`eq:nrmse`) $L_2$-norm-ratio basis:** $\|\hat x - x\|_2 / \|x\|_2 = \mathrm{RMSE}(\text{3200:4000}) / \mathrm{RMS}(x_{\mathrm{true}}[\text{3200:}])$, with denominators:
    $$\mathrm{RMS}(q[3200:]) = 27.001398, \quad \mathrm{RMS}(\dot q[3200:]) = 10.374677, \quad \mathrm{RMS}(\ddot q[3200:]) = 29.316363,$$
    $$\mathrm{RMS}(\eta_{\mathrm{visc}}[3200:]) = 20.749353, \quad \mathrm{RMS}(\eta_{\mathrm{tot}}[3200:]) = 24.014309.$$
  - **Prognosis — archived July 2026 `std(id_truth)` basis (`prognosis_runner.py` `_safe_scale(id_truth)`, used by the Coulomb rows of Table `tab:prognosis`):** $\mathrm{RMSE}(\text{0:4000}) / \mathrm{std}(x_{\mathrm{id}}[\text{0:4000}])$, with denominators `14.798731` ($q$), `9.570234` ($\dot q$), `36.868745` ($\ddot q$), `19.140469` ($\eta_{\mathrm{visc}}$, known $\mu$), `23.093878` ($\eta_{\mathrm{tot}}$, unknown $\mu$).
  - **Prognosis — Eq. (`eq:nrmse`) $L_2$-norm-ratio basis (current `prognosis_runner.py` `_fixed_nrmse`, L375–385):** $\|\hat x - x\|_2 / \|x\|_2$ on `prog_truth` (`0:4000`), with denominators `3.629496` ($q$), `2.604419` ($\dot q$), `34.927842` ($\ddot q$), `5.208837` ($\eta$).
- **Source scripts & outputs:**
  - Recompute script: `codyna/final_experiments/coulomb_table_recompute.py` (uses `` with `uv run python`; vectorized 500-particle MC verified bit-for-bit against `codyna.model.inferrer.particle_rollout_prognosis` on seed 0 with max abs error `0.00e+00` for both cases).
  - Reference CoDyna scripts inspected:
    - `codyna/experiments/ablations/ablation_runner.py`
    - `codyna/experiments/ablations/ablation_runner_autoip.py`
    - `codyna/experiments/ablations/ablation_runner_pinns.py`
    - `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py`
    - `codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_known_mu.py`
    - `codyna/final_experiments/prognosis_comparison/prognosis_runner.py`
  - Outputs: `codyna/final_experiments/results/coulomb_table_recompute/replicates.csv`, `codyna/final_experiments/results/coulomb_table_recompute/summary.csv`.

---

## 2. Side-by-Side Comparison with `Codyna_v3.tex`

### 2.1 Table `tab:identification` (Coulomb friction, seeds 0–4, window `3200:4000`, `train-std` basis)

| Setting | Source / Filter | State NRMSE (`train-std`) | $\eta$ NRMSE (`train-std`) | Latent CRPS | State NRMSE (Eq. `eq:nrmse`) | $\eta$ NRMSE (Eq. `eq:nrmse`) |
|---|---|---:|---:|---:|---:|---:|
| **Known $\mu$** | Paper `tab:identification` (`dupont__codyna_agg.csv`) | `0.056 ± 0.019` | `0.044 ± 4.47e-4` | `0.510 ± 0.004` | — | — |
| **Known $\mu$** | **Recomputed (`known_mu`)** | **`0.0557 ± 0.0193`** | **`0.0445 ± 4.47e-4`** | **`0.5096 ± 0.0035`** | `0.0343 ± 0.0082` | `0.0391 ± 3.93e-4` |
| **Unknown $\mu$** | Paper `tab:identification` (**coupled-row**, `dupont_unk_mu__codyna_agg.csv`) | `0.420 ± 0.105` | `0.092 ± 0.005` ($\eta_{\mathrm{visc}}$ OLS) | `0.853 ± 0.040` ($\eta_{\mathrm{visc}}$ OLS) | `0.2088 ± 0.0479`* | `0.0809 ± 0.0047`* ($\eta_{\mathrm{visc}}$ OLS) |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, $\eta_{\mathrm{visc}}$ OLS — exact `ablation_runner` target)** | **`0.3027 ± 0.0795`** | **`0.1010 ± 0.0113`** | **`0.7586 ± 0.0691`** | **`0.1475 ± 0.0364`** | `0.0888 ± 0.0099` |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, $\eta_{\mathrm{visc}}$ mapper-sep, no oracle $B$)** | **`0.3027 ± 0.0795`** | **`0.1010 ± 0.0112`** | **`0.7669 ± 0.0721`** | **`0.1475 ± 0.0364`** | `0.0887 ± 0.0099` |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, $\eta_{\mathrm{tot}}$ direct filter output)** | **`0.3027 ± 0.0795`** | **`0.0445 ± 4.78e-5`** | **`0.5490 ± 9.58e-4`** | **`0.1475 ± 0.0364`** | **`0.0413 ± 4.44e-5`** |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, $\hat\eta_{\mathrm{map}} = \hat B\hat{\dot q}$)** | **`0.3027 ± 0.0795`** | `0.0736 ± 0.0172` | `0.8432 ± 0.1751` | **`0.1475 ± 0.0364`** | `0.0646 ± 0.0151` |

*\*Coupled-row Eq. (`eq:nrmse`) values taken from `codyna/final_experiments/results/coulomb_coupled_row/summary.csv`.*

**Key findings for Table `tab:identification`:**
1. **Known $\mu$ confirms the paper to every printed digit:** `0.0557 ± 0.0193` (`0.056 ± 0.019`), `0.0445 ± 4.47e-4` (`0.044 ± 4.47e-4`), and `0.5096 ± 0.0035` (`0.510 ± 0.004`).
2. **Unknown $\mu$ with the decoupled filter (`eq:dupont_H_unknown_mu`):**
   - On the matched `train-std` basis used by all other Coulomb rows of `tab:identification`, State NRMSE improves by **28.0%** from `0.420 ± 0.105` to **`0.303 ± 0.080`** (per-component `train-std` NRMSE: $q = 0.8039 \pm 0.2202$, $\dot q = 0.0786 \pm 0.0184$, $\ddot q = 0.0256 \pm 2.45\times10^{-5}$).
   - For the latent column:
     - Against $\eta_{\mathrm{visc}} = B\dot q$ via `ablation_runner.py`'s OLS separation (or mapper separation using $\hat\mu_{\mathrm{mapper}}$, which agrees to 4 decimals): $\eta$ NRMSE is **`0.101 ± 0.011`** (slightly higher than coupled-row `0.092 ± 0.005` because `coupled_row` forced exact cancellation $A\ddot q + \eta_{\mathrm{tot}} = \tau$ while biasing $\hat\mu_{\mathrm{OLS}}$ down to `0.391` vs. decoupled `0.471`), while CRPS improves from `0.853 ± 0.040` to **`0.759 ± 0.069`** (or **`0.767 ± 0.072`** with mapper separation).
     - Against the filter's actual target $\eta_{\mathrm{tot}}$: $\eta_{\mathrm{tot}}$ NRMSE is **`0.0445 ± 4.78e-5`** (`train-std`) / **`0.0413 ± 4.44e-5`** (`eq:nrmse`) and CRPS is **`0.549 ± 9.58e-4`**.
     - Against $\eta_{\mathrm{visc}}$ via the mapped viscous law $\hat B\hat{\dot q}$: NRMSE is **`0.0736 ± 0.0172`** (`train-std`), CRPS **`0.843 ± 0.175`**.

### 2.2 Recovered Mapper Coefficients (Section 4.1, line 1056)

| Parameter | True | Paper (`Codyna_v3.tex` L1056) | Recomputed (`unknown_mu_decoupled`, seeds 0–4) | Recomputed (`known_mu`, seeds 0–4) |
|---|---:|---|---|---|
| $\hat\mu$ (partitioned mapper) | `0.5` | `0.471 ± 0.006` | **`0.4653 ± 0.0083`** (across-seed SD); within-fit posterior SD `0.0421 ± 8.7e-6` | — (known) |
| $\hat\mu_{\mathrm{OLS}}$ (`ablation_runner` L1349, oracle $B=2$) | `0.5` | — *(matches `0.471 ± 0.006` above!)* | `0.4711 ± 0.0062` (across-seed SD); within-fit SD `0.0034 ± 5.0e-4` | — |
| $\hat B$ (mapper) | `2.0` | `1.985 ± 0.048` | **`1.9885 ± 0.0025`** (across-seed SD); within-fit posterior SD **`0.0483 ± 1.6e-4`** | **`1.9674 ± 0.0017`** (across-seed SD); within-fit SD `0.0313 ± 2.7e-5` |
| Active residual term | $\dot q$ | $\dot q$ | `q` (= feature 0 of `state_indices=[1]`, i.e., $\dot q$, 5/5 seeds) | `v` (= $\dot q$ of `state_indices=[0,1]`, 5/5 seeds) |

**Provenance note on line 1056:** The paper's $\hat\mu = 0.471 \pm 0.006$ matches the OLS estimator from `results_codyna/dupont_unk_mu__codyna_agg.csv` (`0.47106 ± 0.00618`), whereas the partitioned `MappingModel.fit_partitioned` in `dupont_unknown_mu.py` recovers $\hat\mu = 0.4653 \pm 0.0083$ across seeds 0–4. For $\hat B$, the paper's `± 0.048` matches the within-fit posterior SD (`0.0483`), whereas the across-seed SD of posterior means is `0.0025` (`1.9885 ± 0.0025`; seed 2 alone gave `1.9853 ± 0.0481`).

### 2.3 Table `tab:prognosis` (Coulomb friction, shifted chirp `0:4000`, seeds 0–4)

| Setting | Source / Basis | State NRMSE (nominal) | $\eta$ NRMSE (nominal) | State CRPS (sigma-point / DPLR-UT) | State CRPS (MC, 500 particles) |
|---|---|---:|---:|---:|---:|
| **Unknown $\mu$** | Paper `tab:prognosis` (archived Jul 31 checkpoints) | `0.056 ± 4.04e-4` | `0.002 ± 4.37e-4` | `1.208 ± 2.10e-4` | `1.209 ± 1.13e-3` |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, `std(id_truth)` basis)** | **`0.05630 ± 4.04e-4`** | **`0.00230 ± 4.37e-4`** | **`1.20804 ± 2.10e-4`** | **`1.20916 ± 2.78e-3`** |
| **Unknown $\mu$** | **Recomputed (`unknown_mu_decoupled`, Eq. `eq:nrmse` $L_2$ basis)** | **`0.06340 ± 4.20e-4`** | **`0.01022 ± 1.94e-3`** | **`1.20804 ± 2.10e-4`** | **`1.20916 ± 2.78e-3`** |
| **Known $\mu$** | Paper `tab:prognosis` (archived Jul 30 checkpoints) | `0.058 ± 4.45e-5` | `0.004 ± 2.19e-4` | `1.328 ± 1.13e-3` | `1.329 ± 1.20e-3` |
| **Known $\mu$** | **Recomputed (`known_mu`, `std(id_truth)` basis)** | **`0.05771 ± 4.45e-5`** | **`0.00433 ± 2.19e-4`** | **`1.32808 ± 1.13e-3`** | **`1.32953 ± 1.05e-3`** |
| **Known $\mu$** | **Recomputed (`known_mu`, Eq. `eq:nrmse` $L_2$ basis)** | **`0.06353 ± 1.26e-4`** | **`0.01590 ± 8.05e-4`** | **`1.32808 ± 1.13e-3`** | **`1.32953 ± 1.05e-3`** |

**Key findings for Table `tab:prognosis`:**
1. **Table `tab:prognosis` for unknown $\mu$ ALREADY came from the decoupled filter** (`dupont_unknown_mu.py` + July 31 `prognosis_runner.py` checkpoints in `codyna/final_experiments/prognosis_comparison/codyna/final_experiments/results/checkpoints/dupont_unknown_mu__seed{0..4}.json`). Our recompute reproduces every nominal NRMSE and DPLR-UT CRPS mean and SD to all six significant digits (`0.056299 ± 4.04e-4`, `0.002304 ± 4.37e-4`, `1.208041 ± 2.10e-4`, plus $\eta$ CRPS `0.323049 ± 7.43e-4`).
2. **Prognosis NRMSE normaliser discrepancy:** Those July 30–31 checkpoints were generated before `prognosis_runner.py` switched `_fixed_nrmse` (L375–385) to Eq. (`eq:nrmse`) (`||pred - true||_2 / ||true||_2`). Consequently, the Coulomb rows in Table `tab:prognosis` (`0.058 / 0.004` and `0.056 / 0.002`) divide prognosis RMSE by `std(id_truth)` (`_safe_scale(id_truth)`, where for unknown $\mu$ column 3 of `truth_id` is $\eta_{\mathrm{tot}}$ with std `23.0939`). Under Eq. (`eq:nrmse`) on `prog_truth`, the exact same nominal rollouts give `0.0634 ± 4.20e-4` (state) and `0.0102 ± 1.94e-3` ($\eta$) for unknown $\mu$, and `0.0635 ± 1.26e-4` (state) and `0.0159 ± 8.05e-4` ($\eta$) for known $\mu$. DPLR-UT predictive-mean and MC ensemble-mean NRMSEs are also recorded in `replicates.csv`/`summary.csv` (for unknown $\mu$ under `eq:nrmse`: DPLR-UT mean `0.0920 ± 8.16e-4` state, `0.0911 ± 2.45e-4` $\eta$; MC mean `0.0918 ± 8.12e-4` state, `0.0911 ± 2.61e-4` $\eta$).

---

## 3. Audit of AutoIP and PINN Normalisation in Table `tab:identification`

**Conclusion: Both AutoIP and PINN rows in Table `tab:identification` are normalised on the `train-std` basis ($\mathrm{RMSE}(\text{3200:4000}) / \mathrm{std}(x_{\mathrm{true}}[\text{:3200}])$), NOT the `eq:nrmse` $L_2$-norm-ratio basis ($\|\hat x - x\|_2 / \|x\|_2$). They are directly comparable ONLY to the `train-std` CoDyna numbers (e.g. `0.303 ± 0.080` for unknown-$\mu$ decoupled CoDyna and `0.056 ± 0.019` for known-$\mu$ CoDyna), NOT to the `eq:nrmse` numbers (`0.1475 ± 0.0364` and `0.0343 ± 0.0082`).**

### Evidence from source files

1. **Shared scoring helpers in `codyna/experiments/ablations/ablation_runner.py`:**
   - Lines 98–111:
     - `_train_std(arr, train_idx)` returns `max(float(np.std(arr[:train_idx])), 1e-12)`.
     - `_state_scales(data, train_idx, **names)` returns `{name: _train_std(arr, train_idx) ...}`.
     - `_nrmse_fixed(pred, true, scale)` returns `_rmse(pred, true) / max(float(scale), 1e-12)`.
   - Lines 143–177:
     - `_metrics(..., nrmse_scale=...)` divides `rmse` by `nrmse_scale` (passed as `_train_std(..., train_idx)`).
     - `_common_state_metrics(prefix, states, scales)` averages `_nrmse_fixed(pred, true, scales[name])` across state components.
2. **AutoIP runner `codyna/experiments/ablations/ablation_runner_autoip.py`:**
   - Imports `_common_state_metrics`, `_metrics_report`, `_state_scales`, `_train_std` directly from `ablation_runner` (lines 55–62).
   - In `_run_dupont` (lines 2401–2426), scores `pred["eta"][train_idx:]` with `nrmse_scale=_train_std(eta_target, train_idx)` and `(q, qdot, qddot)` on `train_idx:` with `scales=_state_scales(data, train_idx, q=data["q_id"], qdot=data["qdot_id"], qddot=data["qddot_id"])`.
   - The same `train-std` helpers are used across all other AutoIP benchmarks in that file: FHN (lines 2577–2595), Burgers (lines 2742–2771), and Allen–Cahn (lines 2912–2927).
3. **PINN runner `codyna/experiments/ablations/ablation_runner_pinns.py`:**
   - Imports `_common_state_metrics`, `_metrics_report`, `_state_scales`, `_train_std` directly from `ablation_runner` (lines 39–48).
   - In `_pinn_dupont` (lines 408–437), scores `mu_id[train_idx:]` with `nrmse_scale=_train_std(eta_id_target, train_idx)` and `(q, qdot, qddot)` on `train_idx:` with `scales=_state_scales(data, train_idx, q=data["q_id"], qdot=data["qdot_id"], qddot=data["qddot_id"])`.
   - The same `train-std` helpers are used across all other PINN benchmarks in that file: FHN (lines 584–602), Burgers (lines 763–779), and Allen–Cahn (lines 914–929).
4. **Algebraic verification on the exact archived CSVs that populated Table `tab:identification`:**
   The exact archive reproducing every Coulomb AutoIP and PINN number in `Codyna_v3.tex` Table `tab:identification` is the archived identification-results bundle (not included in this repository):

   | Archived CSV (`codyna_identification_results3/...`) | Table `tab:identification` (State / $\eta$ / CRPS) | Archived Mean ± SD | Implied Denominators (`RMSE / NRMSE`) |
   |---|---|---|---|
   | `autoip/dupont/dupont__autoip_agg.csv` | `1.634 ± 0.000` / `0.271 ± 0.000` / `3.686 ± 0.000` | `1.633506 ± 0.0` / `0.270687 ± 0.0` / `3.685536 ± 0.0` | $q$: `11.416050`, $\dot q$: `9.117174`, $\ddot q$: `38.498844`, $\eta$: `18.234349` |
   | `autoip/dupont_unk_mu/dupont_unk_mu__autoip_agg.csv` | `1.634 ± 0.000` / `0.309 ± 0.000` / `4.216 ± 0.000` | `1.633506 ± 0.0` / `0.309226 ± 0.0` / `4.216493 ± 0.0` | $q$: `11.416050`, $\dot q$: `9.117174`, $\ddot q$: `38.498844`, $\eta$: `18.234349` |
   | `pinn/dupont/dupont__pinn_agg.csv` | `0.768 ± 0.062` / `0.264 ± 0.017` / `2.191 ± 0.191` | `0.767631 ± 0.061895` / `0.263955 ± 0.016976` / `2.191301 ± 0.191037` | $q$: `11.416050`, $\dot q$: `9.117174`, $\ddot q$: `38.498844`, $\eta$: `18.234349` |
   | `pinn/dupont_unk_mu/dupont_unk_mu__pinn_agg.csv` | `0.723 ± 0.026` / `0.245 ± 0.002` / `2.893 ± 0.063` | `0.723477 ± 0.026485` / `0.244977 ± 0.002422` / `2.892578 ± 0.063488` | $q$: `11.416050`, $\dot q$: `9.117174`, $\ddot q$: `38.498844`, $\eta$: `18.234349` |

   Every implied denominator matches `std(x_true[:3200])` to 6 decimal places (and for `dupont_unk_mu`, `18.234349 = std(id_eta[:3200])`, confirming that those archived Jun 19 AutoIP and PINN runs scored the separated viscous force $\eta_{\mathrm{visc}} = B\dot q$ with learned $\hat\mu$ rather than $\eta_{\mathrm{tot}}$ whose `train-std` is `22.315852`). None of these four rows uses the `eq:nrmse` denominator (`RMS(q[3200:]) = 27.001398`, which is $2.365\times$ larger than `std(q[:3200]) = 11.416050`).

   *(Note: Using the component RMSEs recorded in `results3`, one can also convert the archived AutoIP/PINN rows to the `eq:nrmse` basis for reference: Known-$\mu$ AutoIP State NRMSE `0.9201`, $\eta$ `0.2379`; Unknown-$\mu$ AutoIP State `0.9201`, $\eta$ `0.2717`; Known-$\mu$ PINN State `0.4237 ± 0.0367`, $\eta$ `0.2320 ± 0.0149`; Unknown-$\mu$ PINN State `0.3996 ± 0.0179`, $\eta$ `0.2153 ± 0.0021` — still far worse than decoupled CoDyna's `0.1475 ± 0.0364` / `0.0888 ± 0.0099` on the same `eq:nrmse` basis.)*
