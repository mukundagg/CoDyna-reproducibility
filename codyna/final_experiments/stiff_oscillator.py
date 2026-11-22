"""Independent NumPy/SciPy reconstruction of the stiff-oscillator comparison."""

import argparse
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scienceplots  # registers styles
from scipy.integrate import solve_ivp
from scipy.linalg import expm, solve_continuous_lyapunov

DT = 0.02
TIME = np.arange(501) * DT
RTOL, ATOL = 1e-5, 1e-8
GRID = tuple(product((0.1, 0.3, 1, 3), (0.01, 0.03, 0.1, 0.3, 1, 3)))


def reference(stiffness):
    def drift(t, state):
        q, speed = state
        return [speed, force(t, stiffness) - (stiffness + 1) * speed
                - stiffness * (q + 100 * q**3 + 2e5 * q**5)]

    sol = solve_ivp(drift, (0, TIME[-1]), [0, 0], t_eval=TIME,
                    method="Radau", rtol=1e-10, atol=1e-12)
    if not sol.success:
        raise RuntimeError(sol.message)
    q, speed = sol.y
    noise_sd = 0.02 * np.sqrt(np.mean(q**2))
    observed = q + noise_sd * np.random.default_rng(42).normal(size=q.size)
    return np.array([q, speed, 2e5 * stiffness * q**5]).T, observed, noise_sd


def force(t, stiffness):
    return 0.05 * stiffness * np.sin(t)


def measurement(mean, cov, row, rhs, variance):
    cross = cov @ row
    innovation = row @ cross + variance
    gain = cross / innovation
    transform = np.eye(mean.size) - np.outer(gain, row)
    covariance = transform @ cov @ transform.T + variance * np.outer(gain, gain)
    return mean + gain * rhs, covariance, 0.5 * (np.log(innovation) + rhs**2 / innovation)


def codyna_prediction(decay, scale):
    matrix = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [-1, -3, -3, 0], [0, 0, 0, -decay]])
    diffusion = np.diag([0, 0, 16 / 3, 2 * decay * scale**2])
    stationary = solve_continuous_lyapunov(matrix, -diffusion)
    transition = expm(DT * matrix)
    noise = stationary - transition @ stationary @ transition.T
    return transition, noise


def gplfm_prediction(t, mean, cov, stiffness, sq, su, decay, scale):
    drag = stiffness + 1
    diffusion = np.diag([0, 0, 2 * decay * scale**2])

    def moments(time, packed):
        q, speed, eta = packed[:3]
        a = stiffness * (1 + 300 * (sq * q)**2)
        jacobian = np.array([[0, 1, 0], [-a, -drag, -su / sq], [0, 0, -decay]])
        drift = [speed, force(time, stiffness) / sq - drag * speed
                 - stiffness * (q + 100 * sq**2 * q**3) - su * eta / sq, -decay * eta]
        p, phi = packed[3:].reshape(2, 3, 3)
        return np.r_[drift, (jacobian @ p + p @ jacobian.T + diffusion).ravel(),
                     (jacobian @ phi).ravel()]

    sol = solve_ivp(moments, (t - DT, t), np.r_[mean, cov.ravel(), np.eye(3).ravel()],
                    method="Radau", rtol=RTOL, atol=ATOL)
    if not sol.success:
        raise RuntimeError(sol.message)
    state = sol.y[:, -1]
    pred_cov, transition = state[3:].reshape(2, 3, 3)
    return state[:3], (pred_cov + pred_cov.T) / 2, transition, len(sol.t) - 1, sol.nfev


def fit_candidate(method, stiffness, observed, noise_sd, decay, scale, smooth=False):
    sq, su = np.sqrt(np.mean(observed**2)), np.sqrt(np.mean(force(TIME, stiffness)**2))
    is_codyna = method == "CoDyna"
    n = 4 if is_codyna else 3
    mean, cov = np.zeros(n), 1e-12 * np.eye(n)
    h = np.eye(n)[0]
    nll = 0.0
    history = []
    substeps = evaluations = 0
    if is_codyna:
        transition, noise = codyna_prediction(decay, scale)
    for index, (t, y) in enumerate(zip(TIME, observed)):
        cross = None
        if index:
            if is_codyna:
                pred_mean = transition @ mean
                pred_cov = transition @ cov @ transition.T + noise
                substeps += 1
            else:
                pred_mean, pred_cov, transition, steps, calls = gplfm_prediction(
                    t, mean, cov, stiffness, sq, su, decay, scale
                )
                substeps += steps
                evaluations += calls
            cross = cov @ transition.T
            mean, cov = pred_mean, pred_cov
        pred_mean, pred_cov = mean, cov
        mean, cov, loss = measurement(mean, cov, h, y / sq - mean[0], (noise_sd / sq)**2)
        nll += loss
        if is_codyna:
            q, speed, acceleration, eta = mean
            target = (sq * (acceleration + (stiffness + 1) * speed
                            + stiffness * (q + 100 * sq**2 * q**3))) / su + eta
            row = np.array([stiffness * sq * (1 + 300 * (sq * q)**2) / su,
                            (stiffness + 1) * sq / su, sq / su, 1])
            mean, cov, loss = measurement(mean, cov, row, force(t, stiffness) / su - target, 1e-8)
            nll += loss
        if smooth:
            history.append((mean, cov, pred_mean, pred_cov, cross))
    if not smooth:
        return nll, substeps, evaluations
    smoothed = [history[-1][0]]
    for i in range(len(history) - 2, -1, -1):
        following = history[i + 1]
        gain = np.linalg.solve(following[3], following[4].T).T
        smoothed.append(history[i][0] + gain @ (smoothed[-1] - following[2]))
    trajectory = np.array(smoothed[::-1])[:, [0, 1, n - 1]] * [sq, sq, su]
    return trajectory, substeps, evaluations


def run(output, smoke):
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for stiffness in ((10,) if smoke else (10, 100, 1000)):
        truth, measured, sd = reference(stiffness)
        for method in ("CoDyna", "Nonlinear GPLFM"):
            args = (method, stiffness, measured, sd)
            started = perf_counter()
            candidates = [(fit_candidate(*args, *pair), pair) for pair in (GRID[:1] if smoke else GRID)]
            best = min(candidates, key=lambda row: row[0][0])[1]
            fit_seconds = perf_counter() - started
            started = perf_counter()
            estimate, steps, calls = fit_candidate(*args, *best, smooth=True)
            errors = np.linalg.norm(estimate - truth, axis=0) / np.linalg.norm(truth, axis=0)
            records.append(dict(stiffness=stiffness, method=method, decay=best[0], scale=best[1],
                                displacement_nrmse=errors[0], velocity_nrmse=errors[1],
                                latent_nrmse=errors[2], fit_seconds=fit_seconds,
                                inference_seconds=perf_counter() - started, inference_steps=steps,
                                inference_rhs_calls=calls, fit_steps=sum(r[0][1] for r in candidates),
                                fit_rhs_calls=sum(r[0][2] for r in candidates)))
            pd.DataFrame(records).to_csv(output / "results.csv", index=False)
    plot(pd.DataFrame(records), output)


def plot(frame, output):
    plt.style.use(["science", "no-latex"])
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), constrained_layout=True)
    for method, group in frame.groupby("method", sort=False):
        axes[0].loglog(group.stiffness, group.latent_nrmse, "o-", label=method)
        if method == "Nonlinear GPLFM":
            axes[1].loglog(group.stiffness, group.fit_steps, "o-")
    axes[0].set(xlabel="Stiffness ratio", ylabel="Latent NRMSE")
    axes[1].set(xlabel="Stiffness ratio", ylabel="GPLFM Radau steps (grid search)")
    axes[0].legend(loc="lower right", frameon=True, fancybox=True,
                   facecolor="white", edgecolor="0.8")
    fig.savefig(output / "stiff_oscillator.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(args.output, args.smoke)
