"""Audit rollout accuracy and calibrate an output-error interval off the test record."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import nonlinear_benchmarks
import numpy as np
import pandas as pd

jax.config.update("jax_enable_x64", True)
MASS, DAMPING, STIFFNESS = 5.3722e-6, 2.1905e-4, 0.9932


def simulate(u, q, dt, degree, coefficient, substeps):
    """Roll out from the first displacement and nine-sample velocity estimate."""
    velocity = np.polynomial.polynomial.polyfit(np.arange(9) * dt, q[:9], 3)[1]
    initial = jnp.asarray([q[0], velocity])

    def rhs(state, force):
        pos, speed = state
        acc = (force - DAMPING * speed - STIFFNESS * pos - coefficient * pos**degree) / MASS
        return jnp.array([speed, acc])

    def interval(state, forcings):
        left, right = forcings
        step = dt / substeps
        for index in range(substeps):
            midpoint = left + (right - left) * (index + 0.5) / substeps
            half_increment = (right - left) / (2 * substeps)
            k1 = rhs(state, midpoint - half_increment)
            k2 = rhs(state + step * k1 / 2, midpoint)
            k3 = rhs(state + step * k2 / 2, midpoint)
            k4 = rhs(state + step * k3, midpoint + half_increment)
            state += step * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        return state, state[0]

    _, values = jax.lax.scan(interval, initial, (u[:-1], u[1:]))
    return np.r_[q[0], np.asarray(values)]


def audit(results):
    record = nonlinear_benchmarks.Silverbox(train_test_split=False)
    u, q = (np.asarray(x).ravel() for x in (record.u, record.y))
    u, q = (x - x[49_277:52_350].mean() for x in (u, q))
    dt = record.sampling_time
    assert 40_000 <= 49_277 < 52_350 < 60_350 < 68_350
    calibration = slice(52_350, 60_350)
    validation = slice(60_350, 68_350)
    test = slice(0, 40_000)
    rows = []
    for seed in range(5):
        path = results / f"seed_{seed}.npz"
        if not path.exists():
            continue
        with np.load(path) as data:
            degree = int(data["degree"])
            coefficient = float(data["coefficient"])
            nominal = data["nominal"]
        calibration_pred = simulate(u[calibration], q[calibration], dt, degree, coefficient, 4)
        calibration_error = calibration_pred[9:] - q[calibration][9:]
        half_width = np.quantile(np.abs(calibration_error), 0.95, method="higher")
        validation_pred = simulate(u[validation], q[validation], dt, degree, coefficient, 4)
        validation_error = validation_pred[9:] - q[validation][9:]
        test_error = nominal[9:] - q[test][9:]
        refined = simulate(u[test], q[test], dt, degree, coefficient, 8)
        rows.append({
            "seed": seed,
            "calibration_half_width_mV": 1000 * half_width,
            "validation_coverage_pct": 100 * np.mean(np.abs(validation_error) <= half_width),
            "arrowhead_coverage_pct": 100 * np.mean(np.abs(test_error) <= half_width),
            "rk4_4_vs_8_substep_rmse_mV": 1000 * np.sqrt(np.mean((refined[9:] - nominal[9:])**2)),
        })
    frame = pd.DataFrame(rows)
    frame.to_csv(results / "audit.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    audit(parser.parse_args().results)
