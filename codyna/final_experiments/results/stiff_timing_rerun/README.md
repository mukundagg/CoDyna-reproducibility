# Stiff-oscillator timing rerun

Timing and solver-work check for the cubic-quintic stiff oscillator in the paper
(CoDyna vs. GPLFM, stiffness Lambda in {10, 100, 1000}).

- Script: `codyna/final_experiments/stiff_timing_rerun.py` (reuses `stiff_oscillator.py`, pure NumPy/SciPy).
- Machine: Apple M5, 32 GiB RAM, macOS, Python 3.14.4, NumPy 2.5.3, SciPy 1.18.1.
- Setup: N = 501 samples (dt = 0.02, t in [0, 10]), 2% displacement-RMS noise (`default_rng(42)`), 24-candidate (lambda_eta, b_eta) grid.
- Protocol: full grid search (`fit_seconds`), one untimed warm-up pass, then 3 timed filter+smoother passes; the median is reported.

Run from the repository root:

```bash
uv run python codyna/final_experiments/stiff_timing_rerun.py \
  --output codyna/final_experiments/results/stiff_timing_rerun --repeats 3
```

Files: `replicates.csv` (18 rows), `summary.csv` (6 rows), `candidate_grid_audit.csv`
(all 24 candidates per Lambda and method), `run_metadata.json`.

Wall-clock times depend on hardware. Radau step and RHS counts are deterministic and
reproduce exactly. A single run is reported, so speed-up ratios are order-of-magnitude only.
