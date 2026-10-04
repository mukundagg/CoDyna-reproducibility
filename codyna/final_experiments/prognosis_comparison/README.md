# CoDyna prognosis comparison

This folder runs the paper's paired prognosis experiment entirely in raw
Python: each seed executes one module from `case_pipelines/`, performs one
identification/mapping fit, and propagates that shared fitted problem with both
DPLR-UT and particle Monte Carlo. The notebook only imports this runner.

## Paper run

From the repository's `codyna` directory:

```bash
python final_experiments/prognosis_comparison/prognosis_runner.py
```

Defaults are all seven paper cases, seeds `0 1 2 3 4`, 500 particles, and
particle batches of 100.  Results and per-seed resume checkpoints are written
under `results/` in this folder.

Useful commands:

```bash
# List the exact case identifiers
python final_experiments/prognosis_comparison/prognosis_runner.py --list-cases

# Cheap orchestration check (still performs the selected notebook fit)
python final_experiments/prognosis_comparison/prognosis_runner.py \
  --case fitzhugh_nagumo --seeds 0 --n-particles 8 --batch-size 4

# Force recomputation instead of resuming checkpoints
python final_experiments/prognosis_comparison/prognosis_runner.py --no-resume

# Confirm the selected raw-Python tasks without fitting
python final_experiments/prognosis_comparison/prognosis_runner.py \
  --case dupont_known_mu --case dupont_unknown_mu --dry-run
```

The notebook is a thin UI for the same runner and is suitable for Colab.  A GPU
is strongly recommended for the full 35-fit paper sweep.  Nested `tqdm` bars
show cases, shared-fit seeds, raw-Python stages, DPLR time steps, Monte Carlo
batches, and Monte Carlo time steps.  Pass `--quiet` to disable them.

## Outputs

- `results/prognosis_dplr_vs_mc_per_seed.csv`: two paired rows per case/seed.
- `results/prognosis_dplr_vs_mc_summary.csv`: mean and sample standard deviation
  across the five fitted seeds.
- `results/prognosis_dplr_vs_mc_table.tex`: paper-ready summary table.
- `results/checkpoints/`: restart-safe per-case/per-seed JSON files.
- `results/plots/`: paired state-CRPS, eta-CRPS, and rollout-time figures
  (PDF and PNG). They are generated only after every selected case/seed has
  completed both DPLR-UT and particle Monte Carlo.

The production runner does not import `nbformat`/`nbclient` and does not execute
notebook cells. `generate_case_sources.py` is a development-only regeneration
utility for synchronising the raw case modules with the authoritative notebooks.
The two Allen--Cahn generators use the sparse reference sources in `experiments/`.

For the corrected four-PDE sweep, run `run_pde_spatial_corrections.py`. In
addition to the prognosis files above, it writes:

- `identification_codyna_per_seed.csv` and `identification_codyna_summary.csv`,
  using the ablation runner's held-out interval and the paper's Eq. (31)
  Euclidean-norm NRMSE;
- `spatial_uncertainty/checkpoints/*.json`, with the fitted kernel length scale,
  gamma squared, and row-specific summaries of gamma-squared E_L, Sigma_SPL,
  and final R_phys;
- `spatial_uncertainty_per_seed.csv` and `spatial_uncertainty_summary.csv`.
- `field_artifacts/checkpoints/*.npz`: lossless truth, corrected mean, and
  marginal-standard-deviation fields for the declared representative seed 0;
- `paper_figures/Figure_6_corrected` through `Figure_9_corrected`, written as
  SciencePlots PDF and 300-dpi PNG files.

Figures 6--9 require only the unknown-diffusion Allen--Cahn and sparse Burgers
representative jobs. From the repository root, the single-line command is:

```bash
python codyna/final_experiments/prognosis_comparison/run_corrected_paper_figures.py
```

This regenerates the derived case sources, freshly reruns all five seeds of
both Allen--Cahn settings for Table 3, runs sparse Burgers seed 0 for its field
artifact, verifies all eight PDF/PNG outputs, and fails if any figure is
missing. Allen--Cahn identifies and scores 150 sensor states, then transfers the
recovered law to a 512-point prognosis grid. Earlier text claiming 512 local
identification states was incorrect because the independent local prior and a
free latent term do not identify the 362 unobserved trajectories.
Burgers sparse identification uses 128/256 sites. Both prognosis figures use
their full grids.

Resume mode recomputes these jobs if their older checkpoints lack field
artifacts. Afterward, the figures can be replotted without fitting:

```bash
python codyna/final_experiments/prognosis_comparison/plot_corrected_pde_figures.py --results-dir codyna/final_experiments/prognosis_comparison/results_spatial_corrected --seed 0
```

The unknown-epsilon-squared Allen--Cahn case records an explicit not-applicable
entry because its identification model intentionally has no spatial
pseudo-measurement. The other three PDE configurations record the uncertainty
terms. Existing prognosis checkpoints without these sidecars are recomputed by
the four-case runner even when resume mode is enabled.

Burgers prognosis uses the recovered mapper posterior coefficient in the
physical Rusanov flux and wave speed, evaluates the known forcing at each local
step using the generator's left-endpoint value, and adaptively enforces the paper's CFL bound `dt_local <=
0.45*dx/max(abs(theta*u))`. Prognosis checkpoints produced with the previous
fixed-four-step integrator or standard-deviation-normalized NRMSE are rejected.

`CoDyna DPLR-UT` uses closed-form Gaussian CRPS. `CoDyna Particle MC` uses the
equally weighted empirical ensemble CRPS from the actual nonlinear samples.
Gaussianizing the Monte Carlo ensemble is not used as a headline score.
