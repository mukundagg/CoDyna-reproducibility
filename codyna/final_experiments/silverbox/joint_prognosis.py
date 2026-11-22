"""Silverbox prognosis with an uncertain initial state and coefficient.

Uses the CoDyna library routine ``dplr_ut_uq`` (augmented unscented transform).
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import nonlinear_benchmarks
import numpy as np
import pandas as pd
import scienceplots  # registers the Matplotlib styles

from audit_silverbox import DAMPING, MASS, STIFFNESS
from codyna.model.inferrer import dplr_ut_uq

jax.config.update("jax_enable_x64", True)


def initial_belief(outputs, dt):
    """Estimate covariance of the first displacement and fitted initial velocity."""
    indices = np.arange(9, dtype=float)
    design = np.polynomial.polynomial.polyvander(indices, 3)
    inverse = np.linalg.pinv(design)
    residual = outputs - design @ (inverse @ outputs)
    variance = residual @ residual / (len(outputs) - design.shape[1])
    estimator = np.stack([np.eye(len(outputs))[0], inverse[1] / dt])
    return estimator @ outputs, variance * estimator @ estimator.T, variance


def propagate(forcing, dt, degree, mean, covariance):
    """Propagate [q, speed, coefficient] with CoDyna's augmented unscented transform."""
    forcing = jnp.asarray(forcing)

    def step(k, state, coefficient):
        def rhs(z, force):
            acc = (force - DAMPING * z[1] - STIFFNESS * z[0]
                   - coefficient[0] * z[0] ** degree) / MASS
            return jnp.stack([z[1], acc])

        left, right = forcing[k], forcing[k + 1]
        h = dt / 4
        for substep in range(4):
            a = left + (right - left) * substep / 4
            b = left + (right - left) * (substep + 1) / 4
            mid = (a + b) / 2
            k1 = rhs(state, a)
            k2 = rhs(state + h * k1 / 2, mid)
            k3 = rhs(state + h * k2 / 2, mid)
            k4 = rhs(state + h * k3, b)
            state = state + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return state

    out = dplr_ut_uq(
        np.tile(np.asarray(mean[:2]), (len(forcing), 1)), jax.jit(step),
        np.asarray(mean[2:]), np.asarray(covariance[2:, 2:]),
        P0_z=np.asarray(covariance[:2, :2]),
    )
    return out["ut_mean_state"][:, 0], out["var_state"][:, 0]


def run(source, output, seed_count=5):
    output.mkdir(parents=True, exist_ok=True)
    record = nonlinear_benchmarks.Silverbox(train_test_split=False)
    u, q = (np.asarray(x).ravel() for x in (record.u, record.y))
    u, q = (x[:40_000] - x[49_277:52_350].mean() for x in (u, q))
    dt = float(record.sampling_time)
    state, p0, noise_variance = initial_belief(q[:9], dt)
    rows = []
    for seed in range(seed_count):
        with np.load(source / f"seed_{seed}.npz") as data:
            degree, coefficient = int(data["degree"]), float(data["coefficient"])
            coefficient_sd = float(data["coefficient_sd"])
            nominal = data["nominal"]
        centre = jnp.asarray(np.r_[state, coefficient])
        initial_cov = np.diag([0.0, 0.0, coefficient_sd**2])
        for label in ("coefficient only", "joint initial state and coefficient"):
            if label.startswith("joint"):
                initial_cov[:2, :2] = p0
            mean, var = propagate(u, dt, degree, np.asarray(centre), initial_cov)
            if not (np.isfinite(mean).all() and np.isfinite(var).all()):
                raise ValueError(f"Nonfinite prognosis: seed {seed}, {label}")
            error = (q - mean)[9:]
            state_sd = np.sqrt(np.maximum(var, 0))
            measured_sd = np.sqrt(np.maximum(var, 0) + noise_variance)
            rows.append({
                "seed": seed, "uncertainty": label,
                "nominal_rmse_mV": 1000 * np.sqrt(np.mean((q[9:] - nominal[9:])**2)),
                "state_band_coverage_pct": 100 * np.mean(abs(error) <= 2 * state_sd[9:]),
                "measured_band_coverage_pct": 100 * np.mean(abs(error) <= 2 * measured_sd[9:]),
            })
            if label.startswith("joint"):
                np.savez_compressed(output / f"seed_{seed}.npz", mean=mean,
                                    state_sd=state_sd, measured_sd=measured_sd,
                                    nominal=nominal, measured=q, dt=dt, initial_cov=initial_cov)
    table = pd.DataFrame(rows)
    table.to_csv(output / "per_seed.csv", index=False)
    summary = table.drop(columns="seed").groupby("uncertainty").agg(["mean", "std"])
    summary.to_csv(output / "summary.csv")
    plot_prognosis(output)
    print(f"Initial position SD: {np.sqrt(p0[0, 0]):.6g} V")
    print(f"Initial velocity SD: {np.sqrt(p0[1, 1]):.6g} V/s")
    print(summary.to_string())


def plot_prognosis(output):
    plt.style.use(["science", "no-latex"])
    with np.load(output / "seed_0.npz") as data:
        mean, measured, band = (data[key] for key in ("mean", "measured", "measured_sd"))
        state_sd = data["state_sd"]
        time = np.arange(len(mean)) * float(data["dt"])
    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.4), constrained_layout=True)
    for ax, centre in zip(axes, (30, 60)):
        window = abs(time - centre) <= 0.15
        t = time[window]
        error = 1000 * (mean - measured)[window]
        width = 2000 * band[window]
        inner = 2000 * state_sd[window]
        ax.fill_between(t, error - width, error + width, color="tab:blue",
                        alpha=0.18, label="Measured-output band")
        ax.fill_between(t, error - inner, error + inner, color="tab:blue",
                        alpha=0.45, label="State band")
        ax.plot(t, error, color="tab:red", label="Prediction minus measurement")
        ax.axhline(0, color="black", linestyle="--", lw=0.7, label="Zero error")
        ax.set_ylabel("Voltage error (mV)")
    lower, upper = axes[0].get_ylim()
    axes[0].set_ylim(lower, upper + 0.35 * (upper - lower))
    axes[0].legend(loc="upper right", ncol=2, fontsize=8, frameon=True,
                   fancybox=True, facecolor="white", edgecolor="0.8")
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(output / "joint_prognosis.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--seed-count', type=int, choices=range(1, 6), default=5)
    args = parser.parse_args()
    run(args.source, args.output, args.seed_count)
