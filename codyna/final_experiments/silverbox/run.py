# %% [markdown]
# # Silverbox — manuscript experiment
#
# Use a Jupyter kernel with CoDyna, nonlinear-benchmarks, SciPy, pandas, and
# SciencePlots installed. The loader downloads and caches SNLS80mV on first use.
# Fit on the identification interval and test on the separate arrowhead interval.

# %%
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import nonlinear_benchmarks
import numpy as np
import pandas as pd
import scienceplots  # registers the Matplotlib styles
from scipy.interpolate import CubicSpline

from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.map import Mapper, MapperConfig

jax.config.update("jax_enable_x64", True)
plt.style.use(["science", "no-latex"])
OUTPUT = Path(os.environ.get("SILVERBOX_OUTPUT", "results/silverbox/identification"))
OUTPUT.mkdir(parents=True, exist_ok=True)
MASS, DAMPING, STIFFNESS = 5.3722e-6, 2.1905e-4, 0.9932
REFERENCE_CUBIC = 3.4239
SEEDS = range(int(os.environ.get("SILVERBOX_SEED_COUNT", "5")))
ITERATIONS = int(os.environ.get("SILVERBOX_ITERATIONS", "500"))
SENSOR_SD, BALANCE_SD = 1e-4, 1e-3  # volts; assumed row scales

# %% [markdown]
# ## Data split
#
# Convert the manuscript's one-based inclusive indices to Python slices. Centre
# both channels using the identification interval means. The spline grid is
# used for smoothing. The mapper and evaluation use the original sample grid.

# %%
record = nonlinear_benchmarks.Silverbox(train_test_split=False)
u, q = (np.asarray(channel).ravel() for channel in (record.u, record.y))
dt = float(record.sampling_time)
identification = slice(49_277, 52_350)
arrowhead = slice(0, 40_000)
assert arrowhead.stop <= identification.start
u_id, q_id = u[identification], q[identification]
u_offset, q_offset = u_id.mean(), q_id.mean()
u_id, q_id = u_id - u_offset, q_id - q_offset
u_test, q_test = u[arrowhead] - u_offset, q[arrowhead] - q_offset
original_grid = np.arange(len(q_id))
grid = np.arange(4 * (len(q_id) - 1) + 1) / 4
assert len(q_id) == 3073 and len(grid) == 12_289
observations = jnp.asarray(
    np.stack([CubicSpline(original_grid, x)(grid) for x in (q_id, u_id)], axis=-1)[None]
)

fig, ax = plt.subplots(figsize=(7, 2.1))
ax.plot(np.arange(1, len(u) + 1), u, "k", lw=0.45, label="Input")
ax.axvspan(1, 40_000, color="tab:blue", alpha=0.2, label="Prognosis")
ax.axvspan(49_278, 52_350, color="tab:red", alpha=0.25, label="Identification")
ax.set(xlabel="Sample index", ylabel="Input (V)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=3,
          frameon=True, fancybox=True, facecolor="white", edgecolor="0.8")
fig.savefig(OUTPUT / "silverbox_data_split.pdf", bbox_inches="tight")
plt.show()

# %% [markdown]
# ## Identification and mapping
#
# The state uses derivatives with respect to the original sample index.
# Subsamples are separated by 0.25 index units, so physical derivatives
# divide by the original sampling interval and its square.

# %%
def identify(seed):
    h = jnp.asarray([[1, 0, 0, 0], [STIFFNESS, DAMPING / dt, MASS / dt**2, 1]])
    decoder = Decoder(
        kf=SquareRootKalmanFilterSmoother(),
        library=ComponentLibrary.from_regularities([2, 0], dt=0.25),
        H=h,
        R=jnp.diag(jnp.asarray([SENSOR_SD**2, BALANCE_SD**2])),
    )
    model = InferenceModel(
        decoder=decoder,
        rng_seed=seed,
        rank=4,
        log_lambda_mean_vec=jnp.log(jnp.asarray([0.25, 0.10])),
        log_lambda_std_vec=jnp.asarray([0.6, 0.8]),
        log_sigma_mean_vec=jnp.log(jnp.asarray([q_id.std(), u_id.std()])),
        log_sigma_std_vec=jnp.asarray([1.2, 1.5]),
    )
    initial = jnp.asarray([[[q_id[0]], [0.0], [0.0], [u_id[0] - STIFFNESS * q_id[0]]]])
    prior_covariance = jnp.diag(jnp.asarray([q_id.var()] * 3 + [u_id.var()]))[None]
    inputs = dict(observations=observations, x0=initial, P0=prior_covariance)
    posterior, _ = model.train(**inputs, iterations=ITERATIONS,
                               learning_rate=1e-3, posterior_samples=32)
    smooth = model.infer(**inputs, posterior_params=posterior, n_samples=32, smooth=True)
    scale = np.array([1.0, 1 / dt, 1 / dt**2, 1.0])
    mean = np.asarray(smooth.mean[0, ::4]) * scale
    variance = np.diagonal(np.asarray(smooth.cov[0, ::4]), axis1=-2, axis2=-1) * scale**2
    return mean, np.maximum(variance, 0.0)


def map_law(mean, variance, seed):
    mapper = Mapper(
        X_train=mean[:, :1],
        y_train=mean[:, 3],
        eta_var_train=np.maximum(variance[:, 3], 1e-12),
        config=MapperConfig(
            degree=3, min_degree=2, primitive_ks=(1,), final_k_target=1,
            selector_good_nrmse=float("inf"), strict_topk=True,
            use_products=False, steps=1500, seed=seed,
        ),
    )
    result = mapper.fit()
    assert len(result.selected_terms) == 1
    degree = {"x^2": 2, "x^3": 3}[result.selected_terms[0]]
    return degree, float(result.w[0]), float(np.sqrt(result.coef_cov[0, 0]))

# %% [markdown]
# ## Free-running prognosis
#
# The arrowhead input drives a four-substep RK4 integration. Estimate the
# initial velocity from a cubic fit to the first nine measured outputs.
# Score samples after that window. Propagate the coefficient-only uncertainty
# using the symmetric coefficient perturbations at one posterior standard deviation.

# %%
initial_velocity = np.polynomial.polynomial.polyfit(
    np.arange(9) * dt, q_test[:9], deg=3
)[1]


@jax.jit
def rollout(degree, coefficients):
    def rhs(state, forcing):
        position, velocity = state
        acceleration = (
            forcing - DAMPING * velocity - STIFFNESS * position
            - coefficients * position**degree
        ) / MASS
        return jnp.stack([velocity, acceleration])

    def interval(state, forcing):
        left, right = forcing
        step = dt / 4
        for substep in range(4):
            a = left + (right - left) * substep / 4
            b = left + (right - left) * (substep + 1) / 4
            mid = (a + b) / 2
            k1 = rhs(state, a)
            k2 = rhs(state + step * k1 / 2, mid)
            k3 = rhs(state + step * k2 / 2, mid)
            k4 = rhs(state + step * k3, b)
            state = state + step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return state, state

    start = jnp.broadcast_to(jnp.asarray([q_test[0], initial_velocity])[:, None],
                             (2, coefficients.size))
    _, trace = jax.lax.scan(interval, start, (u_test[:-1], u_test[1:]))
    return jnp.concatenate([start[None], trace], axis=0)


def score(prediction):
    truth = q_test[9:]
    mse = np.mean((prediction[9:] - truth)**2)
    return 100 * mse / np.var(truth), 1000 * np.sqrt(mse)

# %%
rows = []
for seed in SEEDS:
    mean, variance = identify(seed)
    degree, coefficient, sd = map_law(mean, variance, seed)
    trajectories = np.asarray(
        rollout(degree, jnp.asarray([coefficient, coefficient - sd, coefficient + sd, 0]))
    )
    nominal, low, high, linear = trajectories[:, 0, :].T
    band_sd = np.abs(high - low) / 2
    if not np.all(np.isfinite(nominal)):
        raise ValueError(f"Nonfinite rollout for seed {seed}")
    nmse, rmse = score(nominal)
    coverage = 100 * np.mean(np.abs(q_test[9:] - nominal[9:]) <= 2 * band_sd[9:])
    rows.append(dict(seed=seed, degree=degree, coefficient=coefficient,
                     nmse_pct=nmse, rmse_mV=rmse, linear_nmse_pct=score(linear)[0],
                     coverage_pct=coverage))
    np.savez_compressed(OUTPUT / f"seed_{seed}.npz", mean=mean, variance=variance,
                        nominal=nominal, band_sd=band_sd, degree=degree,
                        coefficient=coefficient, coefficient_sd=sd, trajectories=trajectories)
    pd.DataFrame(rows).to_csv(OUTPUT / "per_seed.csv", index=False)

metrics = pd.DataFrame(rows)
summary = metrics.drop(columns=["seed", "degree"]).agg(["mean", "std"]).T
summary.to_csv(OUTPUT / "summary.csv")
print(metrics.to_string(index=False))
print(summary.to_string())

# %% [markdown]
# ## Mapping and prognosis figures
#
# The dashed prognosis curve is the measured voltage. The dashed mapping curve
# is the manuscript's nominal cubic reference. Blue bands represent conditional
# coefficient uncertainty. The benchmark supplies no measured latent force.

# %%
with np.load(OUTPUT / "seed_0.npz") as data:
    mean, variance = data["mean"], data["variance"]
    degree = int(data["degree"])
    coefficient, sd = float(data["coefficient"]), float(data["coefficient_sd"])
    nominal, band_sd = data["nominal"], data["band_sd"]
    trajectories = data["trajectories"]

fig, ax = plt.subplots(figsize=(3.55, 2.35))
x = np.linspace(mean[:, 0].min(), mean[:, 0].max(), 300)
law, spread = coefficient * x**degree, sd * np.abs(x**degree)
ax.plot(x, REFERENCE_CUBIC * x**3, "k--", label="Nominal cubic")
ax.scatter(mean[:, 0], mean[:, 3], s=1, alpha=0.18, color="0.4", label="Smoothed latent mean")
ax.fill_between(x, law - 2 * spread, law + 2 * spread, color="tab:blue", alpha=0.25,
                label=r"Mapper $\pm2\sigma$")
ax.plot(x, law, color="tab:red", label="Mapped law")
ax.set(xlabel="Output voltage (V)", ylabel="Restoring term (V)")
ax.legend(loc="upper left", fontsize=8, frameon=True, fancybox=True,
          facecolor="white", edgecolor="0.8")
fig.savefig(OUTPUT / "silverbox_mapping.pdf", bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(4, 1, figsize=(7, 6.25), constrained_layout=True)
time = np.arange(len(q_test)) * dt
for index, (ax, channel) in enumerate(zip(axes, (0, 1, 0, 0))):
    pred, low, high, linear = trajectories[:, channel, :].T
    window = (time >= 9 * dt)
    if index >= 2:
        centre = (30, 60)[index - 2]
        window &= np.abs(time - centre) <= 0.3
        ax.set_title(f"Zoom near {centre} s")
    t, p, s = time[window], pred[window], np.abs(high[window] - low[window]) / 2
    ax.fill_between(t, p - 2 * s, p + 2 * s, color="tab:blue", alpha=0.25,
                    label=r"$\pm2\sigma$")
    ax.plot(t, linear[window], color="0.55", label="Nominal linear", lw=0.6)
    ax.plot(t, p, color="tab:red", label="CoDyna", lw=0.8)
    if channel == 0:
        ax.plot(t, q_test[window], "k--", label="Measured output", lw=0.7)
    ax.set_ylabel(r"$q$ (V)" if channel == 0 else r"$\dot q$ (V/s)")
axes[0].legend(loc="upper right", ncol=4)
axes[-1].set_xlabel("Time (s)")
fig.savefig(OUTPUT / "silverbox_prognosis.pdf")
plt.show()
