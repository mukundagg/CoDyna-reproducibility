# CoDyna

CoDyna learns coupled dynamics from imperfect differential constraints using
Gaussian-process state-space models and Kalman filtering/smoothing. This
repository contains the installable library, the four benchmark datasets, and
the primary experiment code used for the paper: Coulomb friction,
FitzHugh-Nagumo, Allen--Cahn, and inviscid Burgers.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)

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

The notebooks cover Coulomb friction, FitzHugh-Nagumo, Allen--Cahn, and
inviscid Burgers, including their sparse and unknown-coefficient variants.
The dataset generators are in `codyna/experiments/datasets/simulation/`.

For custom analyses, import the public classes and functions from
`codyna.model`, `codyna.library`, and `codyna.estimators`. A typical workflow
is: construct the inference model, fit the filter/smoother to observations,
pass the filtered state and latent arrays to the mapper, then evaluate the
reported NRMSE and CRPS metrics. The benchmark notebooks show the complete
argument conventions and are the recommended starting point for adapting the
workflow to a new system.

### Fit a mapper

The mapper takes filtered state features `X` and a filtered latent target
`eta`. This example searches quadratic and cubic terms and keeps one active
term:

```python
import numpy as np
from codyna.model.map import Mapper, MapperConfig, nrmse

X = np.asarray(filtered_state)          # shape (n_time, n_features)
eta = np.asarray(filtered_latent).ravel()
mapper = Mapper(
    X_train=X,
    y_train=eta,
    config=MapperConfig(
        degree=3,
        min_degree=2,
        final_k_target=1,
        use_bayesian_refit=True,
    ),
)
fit = mapper.fit()
prediction = mapper.predict(X)
print(fit.law_string())
print("mapper NRMSE:", nrmse(prediction, eta))
```

### Build and run the filter/smoother

`ComponentLibrary` defines the GP-SDE components, `Decoder` connects them to
the observation operator, and `SquareRootKalmanFilterSmoother` performs the
stable forward filter and backward smoother:

```python
import jax.numpy as jnp
from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder

dt = 0.01
library = ComponentLibrary.from_regularities([1, 1], dt=dt)
kf = SquareRootKalmanFilterSmoother()
decoder = Decoder(kf=kf, library=library, H=H, R=R)
```

Here `H` is the linear observation matrix and `R` is its observation-noise
covariance. For a nonlinear observation, pass `H=None` and provide `h=` to
`Decoder` instead.

### Identification and end-to-end CoDyna

`InferenceModel.train` learns the GP-SDE hyperparameters from an observation
array with shape `(batch, time, channels)`. `infer` then returns the filtered
or smoothed state mean and covariance. The mapper is fitted to those outputs:

```python
import jax.numpy as jnp
from codyna.model.inferrer import InferenceModel

model = InferenceModel(rng_seed=0, decoder=decoder, rank=8)
posterior, losses = model.train(
    observations=jnp.asarray(y_train)[None, ...],
    x0=jnp.asarray(x0)[None, ...],
    P0=jnp.asarray(P0)[None, ...],
    iterations=500,
    posterior_samples=120,
)
result = model.infer(
    observations=jnp.asarray(y_all)[None, ...],
    posterior_params=posterior,
    x0=jnp.asarray(x0)[None, ...],
    P0=jnp.asarray(P0)[None, ...],
    smooth=True,
)
filtered_state = result.mean[0]
filtered_covariance = result.cov[0]
```

For an end-to-end identification run, compute the latent target from the
smoothed state (including any known physical terms), fit `Mapper` on the
training interval, and use `mapper.predict` on the held-out interval. For
prognosis, pass the fitted posterior and the learned mapper law to the same
model-specific rollout used by the benchmark notebooks; this preserves the
same state, latent-law, NRMSE, and CRPS definitions as the paper.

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

CoDyna runs on CPU. JAX selects the available device automatically; verify the
active device with:

```bash
uv run python -c "import jax; print(jax.devices())"
```

The repository is currently private while the submission is prepared. The
release will be made public and archived on Zenodo, with its DOI added to the
paper.
