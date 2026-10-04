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

## CoDyna workflow

CoDyna is used in three stages: identification, mapping, and prognosis. The
following snippets show the package-level API. The benchmark notebooks contain
complete observation operators and physical residuals for each system.

### 1. Identification

Define the GP-SDE components, observation model, and square-root Kalman
filter/smoother. Then learn the GP hyperparameters and reconstruct the full
state and latent term from the measurements.

```python
import jax.numpy as jnp

from codyna.estimators.square_root_kalman import (
    SquareRootKalmanFilterSmoother,
)
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel

library = ComponentLibrary.from_regularities(
    regularities=[1, 1, 0],
    dt=dt,
    component_type="matern",
)
decoder = Decoder(
    library=library,
    kf=SquareRootKalmanFilterSmoother(),
    H=jnp.asarray(H),
    R=jnp.asarray(R),
)
model = InferenceModel(decoder=decoder, rng_seed=0, rank=8)

posterior, losses = model.train(
    observations=jnp.asarray(y_train)[None, ...],
    x0=jnp.asarray(x0)[None, ...],
    P0=jnp.asarray(P0)[None, ...],
    iterations=500,
    posterior_samples=120,
)
identification = model.infer(
    observations=jnp.asarray(y_all)[None, ...],
    posterior_params=posterior,
    x0=jnp.asarray(x0)[None, ...],
    P0=jnp.asarray(P0)[None, ...],
    smooth=True,
)
state_mean = identification.mean[0]
state_covariance = identification.cov[0]
```

`y_train` and `y_all` have shape `(time, measurement_channels)`. `H` maps the
augmented state to those channels and `R` is the measurement covariance. For a
nonlinear measurement, use
`SquareRootKalmanFilterSmootherNonlinearMeas` and pass `H=None, h=h` to the
decoder.

### 2. Mapping

Extract the reconstructed physical-state features and latent term from the
identification result. The mapper below searches quadratic and cubic terms,
keeps one active term, and returns a coefficient posterior.

```python
import numpy as np

from codyna.model.map import Mapper, MapperConfig, nrmse

X_train = np.asarray(state_mean[:train_index, state_columns])
eta_train = np.asarray(state_mean[:train_index, latent_column])

mapper = Mapper(
    X_train=X_train,
    y_train=eta_train,
    eta_var_train=np.asarray(
        state_covariance[:train_index, latent_column, latent_column]
    ),
    config=MapperConfig(
        degree=3,
        min_degree=2,
        final_k_target=1,
        use_bayesian_refit=True,
    ),
)
mapped_law = mapper.fit()
eta_prediction = mapper.predict(X_train)

print("Recovered law:", mapped_law.law_string())
print("Mapping NRMSE:", nrmse(eta_prediction, eta_train))
```

If part of the governing equation is known, pass its evaluated design matrix
as `Phi_train` and its term names as `known_names`. The mapper then learns only
the unresolved contribution.

### 3. Prognosis

Prognosis closes the shifted-regime model with `mapped_law` and propagates the
state without assimilating new observations. The time-step function has the
signature `step_fn(k, state, coefficients) -> next_state`. Coefficient and
state uncertainty can be propagated with DPLR-UT:

```python
from codyna.model.inferrer import dplr_ut_uq

prognosis = dplr_ut_uq(
    trajectory=nominal_trajectory,
    step_fn=step_fn,
    c_mean=mapped_law.coef_mean,
    Sigma_c=mapped_law.coef_cov,
    P0_z=initial_state_covariance,
    Q_z=process_covariance,
    rank=16,
)
```

The system-specific `step_fn`, initial condition, forcing, and derived latent
quantities are shown in the corresponding benchmark notebook. This keeps the
identification, mapping, and prognosis definitions identical to those used in
the paper.

## Reproduce the benchmarks

Open the notebooks with:

```bash
uv run jupyter lab codyna/final_experiments
```

They cover Coulomb friction, FitzHugh-Nagumo, Allen--Cahn, and inviscid
Burgers, including sparse and unknown-coefficient variants. Dataset generators
are in `codyna/experiments/datasets/simulation/`.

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

## Addendum: other library utilities

- `codyna.estimators.square_root_kalman` provides linear square-root filtering,
  RTS smoothing, measurement injection, and equality-constraint helpers.
- `codyna.estimators.square_root_kalman_nonlinear_meas` provides the nonlinear
  measurement version used by the implicit Coulomb-friction benchmark.
- `codyna.estimators.periodic_fourier_operator` fits the regularised periodic
  second-derivative operator used by Allen--Cahn.
- `codyna.model.inferrer` provides DPLR-UT propagation, particle propagation,
  Gaussian CRPS, and ensemble CRPS.
- `codyna.model.map` provides polynomial libraries, sparse law selection,
  Bayesian coefficient refitting, prediction, and uncertainty decomposition.

For example:

```python
from codyna.estimators.periodic_fourier_operator import (
    fit_periodic_second_derivative,
)
from codyna.model.inferrer import crps_ensemble, crps_gaussian

derivative = fit_periodic_second_derivative(
    x=sensor_locations,
    training_fields=training_field,
    period=2.0,
)
u_xx = derivative.operator @ stitched_field

score_gaussian = crps_gaussian(mean, std, truth)
score_particles = crps_ensemble(samples, truth)
```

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
