# CoDyna

CoDyna learns coupled dynamics from imperfect differential constraints using
Gaussian-process state-space models and Kalman filtering/smoothing. This
repository contains the installable library, the four benchmark datasets, and
the primary experiment code used for the paper: Coulomb friction,
FitzHugh--Nagumo, Allen--Cahn, and inviscid Burgers.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- No GPU is required. An NVIDIA GPU is optional and can accelerate long sweeps.

## Install

```bash
git clone https://github.com/mukundagg/CoDyna-reproducibility.git
cd CoDyna-reproducibility
uv sync --extra experiments --extra test
```

Run commands with `uv run`; no manual virtual-environment activation is
needed. The package is imported as `codyna`.

## Repository layout

```text
codyna/
  model/                 inference models and decoders
  estimators/            Kalman filters and smoothers
  library/               GP-SDE and component-library code
  final_experiments/     benchmark notebooks and prognosis runner
  experiments/datasets/  stored datasets and simulators
tests/                   package tests
```

## Run the benchmarks

Open the benchmark notebooks with:

```bash
uv run jupyter lab codyna/final_experiments
```

The notebooks cover Coulomb friction, FitzHugh--Nagumo, Allen--Cahn, and
inviscid Burgers, including their sparse and unknown-coefficient variants.
The dataset generators are in `codyna/experiments/datasets/simulation/`.

For custom analyses, import the public classes and functions from
`codyna.model`, `codyna.library`, and `codyna.estimators`. A typical workflow
is: construct the inference model, fit the filter/smoother to observations,
pass the filtered state and latent arrays to the mapper, then evaluate the
reported NRMSE and CRPS metrics. The benchmark notebooks show the complete
argument conventions and are the recommended starting point for adapting the
workflow to a new system.

The paired five-seed prognosis runner is started from the repository root:

```bash
uv run python codyna/final_experiments/prognosis_comparison/prognosis_runner.py --list-cases
uv run python codyna/final_experiments/prognosis_comparison/prognosis_runner.py --case fitzhugh_nagumo --seeds 0
```

With no `--case` or `--seeds` arguments, the runner executes the complete
seven-case, five-seed sweep with 500 Monte Carlo particles:

```bash
uv run python codyna/final_experiments/prognosis_comparison/prognosis_runner.py
```

Use `--n-particles` for a smaller smoke test. Results and resumable
checkpoints are written below
`codyna/final_experiments/prognosis_comparison/results/`; the summary CSV is
`prognosis_dplr_vs_mc_summary.csv`.

## Tests

```bash
uv run pytest
```

## Hardware

CoDyna runs on CPU and does not require an NVIDIA GPU. JAX selects the
available device automatically; verify the active device with:

```bash
uv run python -c "import jax; print(jax.devices())"
```

The repository is currently private while the submission is prepared. The
release will be made public and archived on Zenodo, with its DOI added to the
paper.
