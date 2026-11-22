#!/usr/bin/env python3
"""Recompute the Coulomb (Dupont SDOF) identification and prognosis table rows.

Runs CoDyna on the fixed noisy record ``codyna/experiments/datasets/dupont_sdof.csv``
across seeds 0-4 for both settings:

  1. ``unknown_mu_decoupled`` — Paper Eq. (eq:dupont_H_unknown_mu) &
     ``codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py``:
       y = [qddot_meas, tau_meas - A * qddot_meas]
       H = [[0, 0, 1, 0], [0, 0, 0, 1]]
       R = diag(10 * max(sigma_qddot, 1e-6)^2, A^2 * sigma_qddot^2 + 1e-8)
     Followed by the partitioned ``MappingModel`` (recovering mu_hat, B_hat, Sigma_c)
     and shifted-chirp prognosis with DPLR-UT (full augmented UT, dim 4) and
     500-particle Monte Carlo.

  2. ``known_mu`` — Paper Eq. (eq:dupont_h_known_mu) &
     ``codyna/experiments/ablations/ablation_runner.py`` (``run_codyna_dupont``,
     ``unknown_mu=False``) & ``dupont_known_mu.py``:
       y = [qddot_meas, tau_meas]
       h(x) = [qddot, A * qddot + eta + mu * |C * qddot + D| * sign(qdot)]
       R = diag(10 * max(sigma_qddot, 1e-6)^2, 1e-8)
     Followed by the quadratic-library ``MappingModel`` (recovering B_hat, var(B_hat))
     and shifted-chirp prognosis with DPLR-UT and 500-particle Monte Carlo.

For identification (scored on the final 20%, indices 3200:4000, t in [16, 20) s),
reports metrics on BOTH normalisers:
  - train-std basis (``ablation_runner.py`` / Table tab:identification Coulomb & FHN
    rows: RMSE(3200:4000) / std(true[:3200]))
  - L2-norm-ratio basis (``Codyna_v3.tex`` Eq. eq:nrmse: ||pred - true||_2 / ||true||_2
    on 3200:4000)
and for unknown-mu logs all latent targets:
  - ``eta_tot`` (smoother total latent force vs B*qdot + mu*|C*qddot+D|*sign(qdot))
  - ``eta_visc_ols`` (exact ``ablation_runner.py`` lines 1345-1368 OLS-separated
    viscous residual vs B*qdot, using known B on train window)
  - ``eta_visc_mapper_sep`` (mapper-separated viscous residual
    eta_tot_hat - mu_hat_mapper * phi_hat vs B*qdot, no oracle B)
  - ``eta_map`` (mapper prediction B_hat * qdot_hat vs B*qdot)

For prognosis (full chirp horizon, indices 0:4000, t in [0, 20) s), reports:
  - nominal rollout, DPLR-UT mean, and 500-particle MC mean NRMSEs on BOTH:
    * Eq. eq:nrmse L2-norm-ratio on ``prog_truth`` (current ``prognosis_runner.py``)
    * ``std(id_truth)`` basis (archived July 2026 ``prognosis_runner.py`` checkpoints
      that produced Table tab:prognosis Coulomb rows)
  - State CRPS (mean over q, qdot, qddot) and eta CRPS for DPLR-UT (Gaussian
    marginal) and 500-particle MC (empirical ensemble).

Writes ``results/coulomb_table_recompute/{replicates.csv,summary.csv}``.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
import os
import random
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[2]
FALLBACK_REPO = DEFAULT_REPO
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "coulomb_table_recompute"
SEEDS = (0, 1, 2, 3, 4)
CASES = ("unknown_mu_decoupled", "known_mu")


def _resolve_repo(repo_arg: Path | None) -> Path:
    candidates = [p for p in (repo_arg, DEFAULT_REPO, FALLBACK_REPO) if p is not None]
    for cand in candidates:
        p = cand.expanduser().resolve()
        if (p / "codyna" / "experiments" / "datasets" / "dupont_sdof.csv").is_file():
            return p
    raise FileNotFoundError(
        f"Could not locate CoDyna repo with dupont_sdof.csv (checked {candidates})."
    )


def _rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(
        np.sqrt(
            np.mean(
                (np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)) ** 2
            )
        )
    )


def _nrmse_l2(pred: np.ndarray, true: np.ndarray) -> float:
    """Paper Eq. (eq:nrmse): ||pred - true||_2 / ||true||_2."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(true, dtype=np.float64).ravel()
    return float(np.linalg.norm(p - t) / max(float(np.linalg.norm(t)), 1e-12))


def _nrmse_fixed(pred: np.ndarray, true: np.ndarray, scale: float) -> float:
    """ablation_runner.py / fixed-scale NRMSE: RMSE(pred, true) / scale."""
    return _rmse(pred, true) / max(float(scale), 1e-12)


def _crps_gaussian(mu: np.ndarray, std: np.ndarray, true: np.ndarray) -> float:
    """Paper Eq. (eq:crps): mean Gaussian CRPS."""
    from scipy.special import erf

    mu_a = np.asarray(mu, dtype=np.float64).ravel()
    std_a = np.maximum(np.asarray(std, dtype=np.float64).ravel(), 1e-12)
    true_a = np.asarray(true, dtype=np.float64).ravel()
    z = (true_a - mu_a) / std_a
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    crps = std_a * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def _dupont_nominal_rollout(
    t_vec: np.ndarray,
    dt: float,
    prog_truth: np.ndarray,
    prog_tau: np.ndarray,
    mapper_result: Any,
    A: float,
    C: float,
    D: float,
    mu_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any]:
    """Exact live learned-mapper RK4 rollout from dupont_{known,unknown}_mu.py."""
    from scipy.interpolate import interp1d

    n_steps = len(t_vec)
    tau_interp = interp1d(
        t_vec,
        prog_tau,
        kind="cubic",
        fill_value="extrapolate",
        bounds_error=False,
        assume_sorted=True,
    )

    def sliding_candidates(qdot: float, tau_t: float, eta_t: float, s: float) -> list[float]:
        out: list[float] = []
        denom_pos = A + mu_val * C * s
        if abs(denom_pos) > 1e-12:
            a_pos = (tau_t - eta_t - mu_val * D * s) / denom_pos
            if C * a_pos + D >= -1e-10:
                out.append(float(a_pos))
        denom_neg = A - mu_val * C * s
        if abs(denom_neg) > 1e-12:
            a_neg = (tau_t - eta_t + mu_val * D * s) / denom_neg
            if C * a_neg + D <= 1e-10:
                out.append(float(a_neg))
        uniq: list[float] = []
        for a in out:
            if not any(abs(a - b) < 1e-8 for b in uniq):
                uniq.append(a)
        return uniq

    def solve_accel(
        qdot: float,
        tau_t: float,
        eta_t: float,
        previous_a: float = 0.0,
        previous_s: float = 1.0,
    ) -> tuple[float, float]:
        eps_v = 1e-7
        net_force = tau_t - eta_t
        static_capacity = mu_val * abs(D)
        if abs(qdot) < eps_v and abs(net_force) <= static_capacity:
            return 0.0, 0.0
        if qdot > eps_v:
            s0 = 1.0
        elif qdot < -eps_v:
            s0 = -1.0
        else:
            s0 = previous_s if previous_s != 0.0 else (1.0 if net_force >= 0.0 else -1.0)
        cand = sliding_candidates(qdot, tau_t, eta_t, s0)
        if not cand:
            s0 = -s0
            cand = sliding_candidates(qdot, tau_t, eta_t, s0)
        if not cand:
            return float(-D / C), s0
        return float(min(cand, key=lambda z: abs(z - previous_a))), s0

    def eta_mapper(q_: float, qdot_: float) -> float:
        state = np.array([q_, qdot_, 0.0, 0.0], dtype=np.float64)
        mean, _ = mapper_result.predict(state)
        return float(np.asarray(mean).reshape(-1)[0])

    # Pre-evaluate cubic spline at RK4 stages (bit-for-bit identical to interp1d(tk), etc.)
    tau_k = np.asarray(tau_interp(t_vec), dtype=np.float64)
    tau_half = np.asarray(tau_interp(t_vec + dt / 2.0), dtype=np.float64)
    tau_next = np.asarray(tau_interp(t_vec + dt), dtype=np.float64)

    q_roll = np.zeros(n_steps, dtype=np.float64)
    qdot_roll = np.zeros(n_steps, dtype=np.float64)
    qddot_roll = np.zeros(n_steps, dtype=np.float64)
    eta_roll = np.zeros(n_steps, dtype=np.float64)
    branch_s = np.ones(n_steps, dtype=np.float64)

    q_roll[0] = prog_truth[0, 0]
    qdot_roll[0] = prog_truth[0, 1]
    prev_a, prev_s = 0.0, 1.0

    def rhs_val(tau_val: float, q_: float, qdot_: float, previous_a: float, previous_s: float):
        eta_ = eta_mapper(q_, qdot_)
        a_, s_ = solve_accel(qdot_, tau_val, eta_, previous_a, previous_s)
        if s_ == 0.0:
            return np.array([0.0, 0.0], dtype=np.float64), a_, s_
        return np.array([qdot_, a_], dtype=np.float64), a_, s_

    for k in range(n_steps - 1):
        qv = np.array([q_roll[k], qdot_roll[k]], dtype=np.float64)
        k1, a1, s1 = rhs_val(float(tau_k[k]), qv[0], qv[1], prev_a, prev_s)
        k2, a2, s2 = rhs_val(float(tau_half[k]), *(qv + dt * k1 / 2.0), a1, s1)
        k3, a3, s3 = rhs_val(float(tau_half[k]), *(qv + dt * k2 / 2.0), a2, s2)
        k4, a4, s4 = rhs_val(float(tau_next[k]), *(qv + dt * k3), a3, s3)
        qv_next = qv + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        q_roll[k + 1] = qv_next[0]
        qdot_roll[k + 1] = qv_next[1]

        eta_next = eta_mapper(q_roll[k + 1], qdot_roll[k + 1])
        a_next, s_next = solve_accel(qdot_roll[k + 1], float(prog_tau[k + 1]), eta_next, a4, s4)
        if s_next == 0.0:
            qdot_roll[k + 1] = 0.0
            eta_next = eta_mapper(q_roll[k + 1], qdot_roll[k + 1])
        qddot_roll[k + 1] = a_next
        eta_roll[k + 1] = eta_next
        branch_s[k + 1] = s_next
        prev_a, prev_s = a_next, s_next

    eta_roll[0] = eta_mapper(q_roll[0], qdot_roll[0])
    qddot_roll[0], branch_s[0] = solve_accel(qdot_roll[0], float(prog_tau[0]), eta_roll[0])
    return q_roll, qdot_roll, qddot_roll, eta_roll, branch_s, tau_interp


def _sample_mc_coefficients_batched(
    c_mean: np.ndarray,
    Sigma_c: np.ndarray,
    n_particles: int,
    batch_size: int,
    seed: int,
    sample_mvn_fn: Any,
    jitter: float = 1e-12,
) -> np.ndarray:
    """Exact SeedSequence batching from prognosis_runner.particle_rollout_batched."""
    sizes = [min(batch_size, n_particles - start) for start in range(0, n_particles, batch_size)]
    seed_sequence = np.random.SeedSequence(int(seed)).spawn(len(sizes))
    parts = []
    z0_dummy = np.zeros(2, dtype=np.float64)
    P0_dummy = np.zeros((2, 2), dtype=np.float64)
    for size, child_seed in zip(sizes, seed_sequence):
        rng = np.random.default_rng(int(child_seed.generate_state(1)[0]))
        # Match particle_rollout_prognosis RNG call order: z_particles then c_particles.
        _ = sample_mvn_fn(z0_dummy, P0_dummy, size, rng, jitter=jitter)
        c_part = sample_mvn_fn(c_mean, Sigma_c, size, rng, jitter=jitter)
        parts.append(c_part)
    return np.concatenate(parts, axis=0)


def _mc_rollout_vectorized_unknown_mu(
    z0: np.ndarray,
    c_particles: np.ndarray,
    tau_k: np.ndarray,
    tau_half: np.ndarray,
    tau_next: np.ndarray,
    prog_tau: np.ndarray,
    branch_s_ref: np.ndarray,
    dt: float,
    A: float,
    C: float,
    D: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 500-particle RK4 matching dupont_unknown_mu.py dupont_step_ut."""
    n_particles = c_particles.shape[0]
    n_steps = len(prog_tau)
    mu_p = c_particles[:, 0]
    B_p = c_particles[:, 1]
    static_cap = mu_p * abs(D)
    eps_v = 1e-7

    def branch_and_accel(qdot_: np.ndarray, tau_val: float, fb_s: float) -> tuple[np.ndarray, np.ndarray]:
        net_force = tau_val - B_p * qdot_
        stick = (np.abs(qdot_) < eps_v) & (np.abs(net_force) <= static_cap)
        fb = fb_s if fb_s != 0.0 else None
        if fb is None:
            fb_arr = np.where(net_force >= 0.0, 1.0, -1.0)
        else:
            fb_arr = np.full(n_particles, fb, dtype=np.float64)
        s = np.where(qdot_ > eps_v, 1.0, np.where(qdot_ < -eps_v, -1.0, fb_arr))
        s = np.where(stick, 0.0, s)
        denom = A + mu_p * C * s
        safe_denom = np.where(np.abs(denom) < 1e-12, np.where(denom < 0.0, -1e-12, 1e-12), denom)
        a = np.where(np.abs(s) < 0.5, 0.0, (tau_val - B_p * qdot_ - mu_p * D * s) / safe_denom)
        return s, a

    def rhs_vec(z_arr: np.ndarray, tau_val: float, fb_s: float) -> np.ndarray:
        qdot_ = z_arr[:, 1]
        s, a = branch_and_accel(qdot_, tau_val, fb_s)
        moving = np.abs(s) >= 0.5
        out = np.zeros_like(z_arr)
        out[moving, 0] = qdot_[moving]
        out[moving, 1] = a[moving]
        return out

    traj = np.zeros((n_particles, n_steps, 2), dtype=np.float64)
    qddot_s = np.zeros((n_particles, n_steps), dtype=np.float64)
    eta_s = np.zeros((n_particles, n_steps), dtype=np.float64)
    z = np.broadcast_to(z0[None, :], (n_particles, 2)).copy()
    traj[:, 0, :] = z

    for k in range(n_steps):
        fb_s = float(branch_s_ref[k])
        _, qddot_s[:, k] = branch_and_accel(z[:, 1], float(prog_tau[k]), fb_s)
        eta_s[:, k] = B_p * z[:, 1]
        if k >= n_steps - 1:
            continue
        k1 = rhs_vec(z, float(tau_k[k]), fb_s)
        k2 = rhs_vec(z + 0.5 * dt * k1, float(tau_half[k]), fb_s)
        k3 = rhs_vec(z + 0.5 * dt * k2, float(tau_half[k]), fb_s)
        k4 = rhs_vec(z + dt * k3, float(tau_next[k]), fb_s)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[:, k + 1, :] = z

    return traj, qddot_s, eta_s


def _mc_rollout_vectorized_known_mu(
    z0: np.ndarray,
    c_particles: np.ndarray,
    prog_tau: np.ndarray,
    dt: float,
    A: float,
    C: float,
    D: float,
    mu_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized 500-particle RK4 matching prognosis_runner.py _dupont_problem(unknown_mu=False)."""
    n_particles = c_particles.shape[0]
    n_steps = len(prog_tau)
    B_p = c_particles[:, 0]

    def accel_vec(k_idx: int, z_arr: np.ndarray) -> np.ndarray:
        qdot_ = z_arr[:, 1]
        tau_val = float(prog_tau[k_idx])
        s = np.where(np.abs(qdot_) > 1e-7, np.sign(qdot_), np.sign(tau_val - B_p * qdot_))
        s = np.where(s == 0.0, 1.0, s)
        return (tau_val - B_p * qdot_ - mu_val * D * s) / (A + mu_val * C * s)

    def rhs_vec(k_idx: int, z_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(z_arr)
        out[:, 0] = z_arr[:, 1]
        out[:, 1] = accel_vec(k_idx, z_arr)
        return out

    traj = np.zeros((n_particles, n_steps, 2), dtype=np.float64)
    qddot_s = np.zeros((n_particles, n_steps), dtype=np.float64)
    eta_s = np.zeros((n_particles, n_steps), dtype=np.float64)
    z = np.broadcast_to(z0[None, :], (n_particles, 2)).copy()
    traj[:, 0, :] = z

    for k in range(n_steps):
        qddot_s[:, k] = accel_vec(k, z)
        eta_s[:, k] = B_p * z[:, 1]
        if k >= n_steps - 1:
            continue
        k1 = rhs_vec(k, z)
        k2 = rhs_vec(k, z + 0.5 * dt * k1)
        k3 = rhs_vec(k, z + 0.5 * dt * k2)
        k4 = rhs_vec(min(k + 1, n_steps - 1), z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        traj[:, k + 1, :] = z

    return traj, qddot_s, eta_s


def _run_one(task: tuple[str, str, int, int, int, bool]) -> dict[str, Any]:
    repo_str, case, seed, iterations, n_particles, verify_mc = task

    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )

    repo = Path(repo_str).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import pandas as pd
    from scipy.linalg import block_diag as scipy_block_diag

    from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
    from codyna.estimators.square_root_kalman_nonlinear_meas import (
        SquareRootKalmanFilterSmootherNonlinearMeas,
    )
    from codyna.library.builder import ComponentLibrary
    from codyna.model.decoder import Decoder
    from codyna.model.inferrer import (
        InferenceModel,
        PredictionResult,
        _sample_mvn,
        crps_ensemble,
        crps_gaussian,
        dplr_ut_uq,
        particle_rollout_prognosis,
    )
    from codyna.model.mapper import MappingModel

    random.seed(seed)
    np.random.seed(seed)
    t_start = perf_counter()

    csv_path = repo / "codyna" / "experiments" / "datasets" / "dupont_sdof.csv"
    df = pd.read_csv(csv_path)

    A, B_true, C, D, mu_true = 1.0, 2.0, 0.3, 2.0, 0.5
    t_vec = df["t"].to_numpy(dtype=np.float64)
    dt = float(t_vec[1] - t_vec[0])
    n_steps = len(t_vec)
    train_idx = int(0.8 * n_steps)  # 3200 of 4000
    sl = slice(train_idx, n_steps)

    q_true = df["id_q"].to_numpy(dtype=np.float64)
    qdot_true = df["id_qdot"].to_numpy(dtype=np.float64)
    qddot_true = df["id_qddot"].to_numpy(dtype=np.float64)
    eta_visc_true = df["id_eta"].to_numpy(dtype=np.float64)
    qddot_meas = df["id_qddot_meas"].to_numpy(dtype=np.float64)
    tau_meas = df["id_tau_meas"].to_numpy(dtype=np.float64)

    friction_basis_true = np.abs(C * qddot_true + D) * np.sign(qdot_true)
    eta_tot_true = eta_visc_true + mu_true * friction_basis_true

    prog_truth = np.column_stack([
        df["prog_q"].to_numpy(dtype=np.float64),
        df["prog_qdot"].to_numpy(dtype=np.float64),
        df["prog_qddot"].to_numpy(dtype=np.float64),
        df["prog_eta"].to_numpy(dtype=np.float64),
    ])
    prog_tau = df["prog_tau"].to_numpy(dtype=np.float64)

    qddot_noise_std = float(np.std(qddot_meas - qddot_true))
    R_qddot = float(10.0 * max(qddot_noise_std, 1e-6) ** 2)
    P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-15

    # ── 1. Identification stage ──────────────────────────────────────────────
    t_id0 = perf_counter()
    lib = ComponentLibrary.from_regularities(
        regularities=[2, 0], dt=dt, component_type="matern"
    )

    if case == "unknown_mu_decoupled":
        y_meas = np.column_stack([qddot_meas, tau_meas - A * qddot_meas])
        R_row2 = float(A**2 * qddot_noise_std**2 + 1e-8)
        H_id = jnp.array(
            [[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=jnp.float64,
        )
        R_id = jnp.diag(jnp.array([R_qddot, R_row2], dtype=jnp.float64))
        eta_total0 = float(tau_meas[0] - A * qddot_true[0])
        x0_id = jnp.array(
            [q_true[0], qdot_true[0], qddot_true[0], eta_total0], dtype=jnp.float64
        ).reshape(4, 1)
        kf = SquareRootKalmanFilterSmoother()
        dec = Decoder(kf=kf, library=lib, H=H_id, h=None, R=R_id)
    elif case == "known_mu":
        y_meas = np.column_stack([qddot_meas, tau_meas])
        R_row2 = 1e-8

        def h_id(x_state):
            qdot_ = x_state[1, 0]
            qddot_ = x_state[2, 0]
            eta_ = x_state[3, 0]
            tau_pred = A * qddot_ + eta_ + mu_true * jnp.abs(C * qddot_ + D) * jnp.sign(qdot_)
            return jnp.array([qddot_, tau_pred], dtype=x_state.dtype)

        R_id = jnp.diag(jnp.array([R_qddot, R_row2], dtype=jnp.float64))
        x0_id = jnp.array(
            [q_true[0], qdot_true[0], qddot_true[0], eta_visc_true[0]], dtype=jnp.float64
        ).reshape(4, 1)
        kf = SquareRootKalmanFilterSmootherNonlinearMeas()
        dec = Decoder(kf=kf, library=lib, H=None, h=h_id, R=R_id)
    else:
        raise ValueError(f"Unknown case: {case}")

    mdl = InferenceModel(decoder=dec, rng_seed=seed, rank=8)
    y_train = jnp.array(y_meas[:train_idx], dtype=jnp.float64)[None]
    y_full = jnp.array(y_meas, dtype=jnp.float64)[None]

    posterior_params, losses = mdl.train(
        observations=y_train,
        x0=x0_id[None, ...],
        P0=P0_id[None, ...],
        iterations=iterations,
    )
    result = mdl.infer(
        observations=y_full,
        posterior_params=posterior_params,
        x0=x0_id[None, ...],
        P0=P0_id[None, ...],
        smooth=True,
    )
    id_seconds = perf_counter() - t_id0

    result_4 = PredictionResult(
        mean=np.asarray(result.mean, dtype=np.float64)[..., :4],
        samples=np.asarray(result.samples, dtype=np.float64)[..., :4],
        cov=np.asarray(result.cov, dtype=np.float64)[..., :4, :4],
    )
    mean_full = result_4.mean[0]  # (4000, 4)
    cov_full = result_4.cov[0]    # (4000, 4, 4)
    std_full = np.sqrt(np.maximum(np.diagonal(cov_full, axis1=1, axis2=2), 1e-24))

    # ── 2. Mapping stage (exact dupont_{unknown,known}_mu.py) ────────────────
    t_map0 = perf_counter()
    if case == "unknown_mu_decoupled":
        def dupont_phi_fn(z):
            z = jnp.asarray(z)
            qdot_ = z[..., 1]
            qddot_ = z[..., 2]
            basis = jnp.abs(C * qddot_ + D) * jnp.sign(qdot_)
            return basis[..., None]

        mapper = MappingModel(
            state_indices=[1],
            eta_index=3,
            use_kernel_basis=False,
            degree=1,
            min_degree=1,
            k_target=1,
            epochs=2500,
            warmup_epochs=600,
            lr=1e-3,
            lr_lam=1e-5,
            lam_init=1e-3,
            lam_max=0.05,
            train_threshold=0.3,
            eval_threshold=0.25,
            prior_sigma0=50.0,
            show_progress=False,
        )
        mapper_result = mapper.fit_partitioned(
            result_4,
            phi_fn=dupont_phi_fn,
            mu0=jnp.array([0.0], dtype=jnp.float64),
            phi_names=["dupont_friction_basis"],
        )[0]
        mu_hat = float(np.asarray(mapper_result.known_mu).reshape(-1)[0])
        known_cov = np.asarray(
            mapper_result.mapper.result.coef_cov[
                : mapper_result.known_dim, : mapper_result.known_dim
            ],
            dtype=np.float64,
        ).reshape(mapper_result.known_dim, mapper_result.known_dim)
        mu_sd = float(np.sqrt(max(float(known_cov[0, 0]), 0.0)))
        B_hat = float(np.asarray(mapper_result.active_weights, dtype=np.float64).reshape(-1)[0])
        B_sd = float(
            np.sqrt(max(float(np.asarray(mapper_result.active_variances).reshape(-1)[0]), 0.0))
        )
        if mapper_result.joint_coef_cov is not None:
            Sigma_c = np.asarray(mapper_result.joint_coef_cov, dtype=np.float64)
        else:
            active_var = np.asarray(mapper_result.active_variances, dtype=np.float64).reshape(-1)
            Sigma_c = scipy_block_diag(known_cov, np.diag(active_var))
        Sigma_c = 0.5 * (Sigma_c + Sigma_c.T) + 1e-16 * np.eye(2)
        c_mean = np.array([mu_hat, B_hat], dtype=np.float64)
        rollout_mu = mu_hat
        active_terms = "|".join(str(n) for n in mapper_result.active_names)
    else:
        mapper = MappingModel(
            state_indices=[0, 1],
            eta_index=3,
            use_kernel_basis=True,
            degree=2,
            k_target=1,
            epochs=15000,
            warmup_epochs=5000,
            lr=1e-3,
            lr_lam=1e-5,
            lam_init=1e-3,
            lam_max=0.05,
            train_threshold=0.3,
            eval_threshold=0.3,
            prior_sigma0=50.0,
            show_progress=False,
        )
        mapper_result = mapper.fit(result_4, per_partition=False)[0]
        mu_hat = float("nan")
        mu_sd = float("nan")
        B_hat = float(np.asarray(mapper_result.active_weights, dtype=np.float64).reshape(-1)[0])
        B_var = float(
            max(float(np.asarray(mapper_result.active_variances).reshape(-1)[0]), 1e-16)
        )
        B_sd = float(np.sqrt(B_var))
        Sigma_c = np.array([[B_var]], dtype=np.float64)
        c_mean = np.array([B_hat], dtype=np.float64)
        rollout_mu = mu_true
        active_terms = "|".join(str(n) for n in mapper_result.active_names)
    map_seconds = perf_counter() - t_map0

    # ── 3. Identification metrics (scored on final 20%: 3200:4000) ───────────
    q_scale = float(np.std(q_true[:train_idx]))
    qdot_scale = float(np.std(qdot_true[:train_idx]))
    qddot_scale = float(np.std(qddot_true[:train_idx]))
    eta_visc_scale = float(np.std(eta_visc_true[:train_idx]))
    eta_tot_scale = float(np.std(eta_tot_true[:train_idx]))

    q_hat, qdot_hat, qddot_hat = mean_full[sl, 0], mean_full[sl, 1], mean_full[sl, 2]
    q_sd, qdot_sd, qddot_sd = std_full[sl, 0], std_full[sl, 1], std_full[sl, 2]

    q_rmse = _rmse(q_hat, q_true[sl])
    qdot_rmse = _rmse(qdot_hat, qdot_true[sl])
    qddot_rmse = _rmse(qddot_hat, qddot_true[sl])

    # train-std basis (ablation_runner.py / Table tab:identification)
    q_nrmse_ts = _nrmse_fixed(q_hat, q_true[sl], q_scale)
    qdot_nrmse_ts = _nrmse_fixed(qdot_hat, qdot_true[sl], qdot_scale)
    qddot_nrmse_ts = _nrmse_fixed(qddot_hat, qddot_true[sl], qddot_scale)
    id_state_nrmse_train_std = float(np.mean([q_nrmse_ts, qdot_nrmse_ts, qddot_nrmse_ts]))

    # Eq. (eq:nrmse) L2-norm-ratio basis
    q_nrmse_l2 = _nrmse_l2(q_hat, q_true[sl])
    qdot_nrmse_l2 = _nrmse_l2(qdot_hat, qdot_true[sl])
    qddot_nrmse_l2 = _nrmse_l2(qddot_hat, qddot_true[sl])
    id_state_nrmse_l2 = float(np.mean([q_nrmse_l2, qdot_nrmse_l2, qddot_nrmse_l2]))

    id_state_crps = float(
        np.mean([
            _crps_gaussian(q_hat, q_sd, q_true[sl]),
            _crps_gaussian(qdot_hat, qdot_sd, qdot_true[sl]),
            _crps_gaussian(qddot_hat, qddot_sd, qddot_true[sl]),
        ])
    )

    # Mapper prediction of viscous eta on smoothed trajectory
    eta_map_full, eta_map_var = mapper_result.predict(mean_full)
    eta_map_full = np.asarray(eta_map_full, dtype=np.float64).reshape(-1)
    eta_map_sd = np.sqrt(np.maximum(np.asarray(eta_map_var, dtype=np.float64).reshape(-1), 1e-12))
    id_eta_map_nrmse_train_std = _nrmse_fixed(eta_map_full[sl], eta_visc_true[sl], eta_visc_scale)
    id_eta_map_nrmse_l2 = _nrmse_l2(eta_map_full[sl], eta_visc_true[sl])
    id_eta_map_crps = _crps_gaussian(eta_map_full[sl], eta_map_sd[sl], eta_visc_true[sl])

    if case == "unknown_mu_decoupled":
        # (a) Direct smoother output: eta_tot
        eta_tot_hat_full = mean_full[:, 3]
        eta_tot_sd_full = std_full[:, 3]
        id_eta_tot_rmse = _rmse(eta_tot_hat_full[sl], eta_tot_true[sl])
        id_eta_tot_nrmse_train_std = _nrmse_fixed(eta_tot_hat_full[sl], eta_tot_true[sl], eta_tot_scale)
        id_eta_tot_nrmse_l2 = _nrmse_l2(eta_tot_hat_full[sl], eta_tot_true[sl])
        id_eta_tot_crps = _crps_gaussian(eta_tot_hat_full[sl], eta_tot_sd_full[sl], eta_tot_true[sl])

        # (b) Exact ablation_runner.py lines 1345-1368 OLS-separated viscous residual
        friction_basis_hat = np.abs(C * mean_full[:, 2] + D) * np.sign(mean_full[:, 1])
        resid_train = eta_tot_hat_full[:train_idx] - B_true * mean_full[:train_idx, 1]
        design_train = friction_basis_hat[:train_idx]
        mu_hat_ols = float(np.linalg.lstsq(design_train[:, None], resid_train, rcond=None)[0][0])
        mu_resid_ols = resid_train - mu_hat_ols * design_train
        mu_sd_ols = float(
            np.sqrt(
                np.sum(mu_resid_ols**2)
                / max(train_idx - 1, 1)
                / max(np.sum(design_train**2), 1e-12)
            )
        )
        eta_visc_ols_hat = eta_tot_hat_full - mu_hat_ols * friction_basis_hat
        eta_visc_ols_sd = np.sqrt(eta_tot_sd_full**2 + friction_basis_hat**2 * mu_sd_ols**2)
        id_eta_visc_ols_rmse = _rmse(eta_visc_ols_hat[sl], eta_visc_true[sl])
        id_eta_visc_ols_nrmse_train_std = _nrmse_fixed(
            eta_visc_ols_hat[sl], eta_visc_true[sl], eta_visc_scale
        )
        id_eta_visc_ols_nrmse_l2 = _nrmse_l2(eta_visc_ols_hat[sl], eta_visc_true[sl])
        id_eta_visc_ols_crps = _crps_gaussian(
            eta_visc_ols_hat[sl], eta_visc_ols_sd[sl], eta_visc_true[sl]
        )

        # (c) Mapper-separated viscous residual (no oracle B): eta_tot_hat - mu_hat_mapper * phi_hat
        eta_visc_msep_hat = eta_tot_hat_full - mu_hat * friction_basis_hat
        eta_visc_msep_sd = np.sqrt(eta_tot_sd_full**2 + friction_basis_hat**2 * mu_sd**2)
        id_eta_visc_msep_rmse = _rmse(eta_visc_msep_hat[sl], eta_visc_true[sl])
        id_eta_visc_msep_nrmse_train_std = _nrmse_fixed(
            eta_visc_msep_hat[sl], eta_visc_true[sl], eta_visc_scale
        )
        id_eta_visc_msep_nrmse_l2 = _nrmse_l2(eta_visc_msep_hat[sl], eta_visc_true[sl])
        id_eta_visc_msep_crps = _crps_gaussian(
            eta_visc_msep_hat[sl], eta_visc_msep_sd[sl], eta_visc_true[sl]
        )

        # Primary ablation_runner-compatible eta columns
        id_eta_nrmse_train_std = id_eta_visc_ols_nrmse_train_std
        id_eta_nrmse_l2 = id_eta_visc_ols_nrmse_l2
        id_eta_crps = id_eta_visc_ols_crps
        id_eta_rmse = id_eta_visc_ols_rmse
    else:
        # Known-mu: state[:, 3] IS directly viscous eta = B*qdot
        eta_hat_full = mean_full[:, 3]
        eta_sd_full = std_full[:, 3]
        id_eta_rmse = _rmse(eta_hat_full[sl], eta_visc_true[sl])
        id_eta_nrmse_train_std = _nrmse_fixed(eta_hat_full[sl], eta_visc_true[sl], eta_visc_scale)
        id_eta_nrmse_l2 = _nrmse_l2(eta_hat_full[sl], eta_visc_true[sl])
        id_eta_crps = _crps_gaussian(eta_hat_full[sl], eta_sd_full[sl], eta_visc_true[sl])

        id_eta_tot_rmse = float("nan")
        id_eta_tot_nrmse_train_std = float("nan")
        id_eta_tot_nrmse_l2 = float("nan")
        id_eta_tot_crps = float("nan")
        mu_hat_ols = float("nan")
        mu_sd_ols = float("nan")
        id_eta_visc_ols_rmse = float("nan")
        id_eta_visc_ols_nrmse_train_std = float("nan")
        id_eta_visc_ols_nrmse_l2 = float("nan")
        id_eta_visc_ols_crps = float("nan")
        id_eta_visc_msep_rmse = float("nan")
        id_eta_visc_msep_nrmse_train_std = float("nan")
        id_eta_visc_msep_nrmse_l2 = float("nan")
        id_eta_visc_msep_crps = float("nan")

    # ── 4. Prognosis stage (nominal + DPLR-UT + 500-particle MC) ─────────────
    t_prog0 = perf_counter()
    q_roll, qdot_roll, qddot_roll, eta_roll, branch_s_roll, tau_interp = _dupont_nominal_rollout(
        t_vec=t_vec,
        dt=dt,
        prog_truth=prog_truth,
        prog_tau=prog_tau,
        mapper_result=mapper_result,
        A=A,
        C=C,
        D=D,
        mu_val=rollout_mu,
    )
    trajectory = np.column_stack([q_roll, qdot_roll])
    max_var = 4.0 * float(np.var(trajectory))
    tau_k = np.asarray(tau_interp(t_vec), dtype=np.float64)
    tau_half = np.asarray(tau_interp(t_vec + dt / 2.0), dtype=np.float64)
    tau_next = np.asarray(tau_interp(t_vec + dt), dtype=np.float64)

    if case == "unknown_mu_decoupled":
        def _accel_ut(qdot_: float, tau_: float, mu_: float, B_: float, s_: float) -> float:
            if abs(s_) < 0.5:
                return 0.0
            denom = A + mu_ * C * s_
            if abs(denom) < 1e-12:
                denom = np.sign(denom) * 1e-12 if denom != 0.0 else 1e-12
            return (tau_ - B_ * qdot_ - mu_ * D * s_) / denom

        def _branch_ut(k_: int, qdot_: float, tau_: float, mu_: float, B_: float) -> float:
            eps_v = 1e-7
            net_force = tau_ - B_ * qdot_
            if abs(qdot_) < eps_v and abs(net_force) <= mu_ * abs(D):
                return 0.0
            if qdot_ > eps_v:
                return 1.0
            if qdot_ < -eps_v:
                return -1.0
            fb = float(branch_s_roll[int(np.clip(k_, 0, len(branch_s_roll) - 1))])
            return fb if fb != 0.0 else (1.0 if net_force >= 0.0 else -1.0)

        def _rhs_ut(tau_val: float, z_: np.ndarray, mu_: float, B_: float, k_: int) -> np.ndarray:
            qdot_ = float(z_[1])
            s_ = _branch_ut(k_, qdot_, tau_val, mu_, B_)
            a_ = _accel_ut(qdot_, tau_val, mu_, B_, s_)
            if abs(s_) < 0.5:
                return np.zeros(2, dtype=np.float64)
            return np.array([qdot_, a_], dtype=np.float64)

        def step_fn(k: int, z: Any, c: Any) -> np.ndarray:
            z0 = np.asarray(z, dtype=np.float64).reshape(2)
            c0 = np.asarray(c, dtype=np.float64).reshape(2)
            mu_, B_ = float(c0[0]), float(c0[1])
            k1 = _rhs_ut(float(tau_k[k]), z0, mu_, B_, k)
            k2 = _rhs_ut(float(tau_half[k]), z0 + 0.5 * dt * k1, mu_, B_, k)
            k3 = _rhs_ut(float(tau_half[k]), z0 + 0.5 * dt * k2, mu_, B_, k)
            k4 = _rhs_ut(float(tau_next[k]), z0 + dt * k3, mu_, B_, k)
            return z0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        def qddot_fn(k: int, z: Any, c: Any) -> float:
            qdot_ = float(z[1])
            tau_ = float(prog_tau[k])
            mu_, B_ = float(c[0]), float(c[1])
            s_ = _branch_ut(k, qdot_, tau_, mu_, B_)
            return _accel_ut(qdot_, tau_, mu_, B_, s_)

        def eta_fn(k: int, z: Any, c: Any) -> float:
            return float(c[1]) * float(z[1])

        id_truth_full = np.column_stack([q_true, qdot_true, qddot_true, eta_tot_true])
    else:
        def qddot_fn(k: int, z: Any, c: Any) -> float:
            qdot_ = float(z[1])
            B_ = float(c[0])
            tau_ = float(prog_tau[k])
            s_ = float(np.sign(qdot_)) if abs(qdot_) > 1e-7 else float(np.sign(tau_ - B_ * qdot_))
            if s_ == 0.0:
                s_ = 1.0
            return (tau_ - B_ * qdot_ - mu_true * D * s_) / (A + mu_true * C * s_)

        def _rhs_known(k_idx: int, z_: np.ndarray, c_: np.ndarray) -> np.ndarray:
            return np.array([float(z_[1]), qddot_fn(k_idx, z_, c_)], dtype=np.float64)

        def step_fn(k: int, z: Any, c: Any) -> np.ndarray:
            z0 = np.asarray(z, dtype=np.float64).reshape(2)
            c0 = np.asarray(c, dtype=np.float64).reshape(1)
            k1 = _rhs_known(k, z0, c0)
            k2 = _rhs_known(k, z0 + 0.5 * dt * k1, c0)
            k3 = _rhs_known(k, z0 + 0.5 * dt * k2, c0)
            k4 = _rhs_known(min(k + 1, n_steps - 1), z0 + dt * k3, c0)
            return z0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        def eta_fn(k: int, z: Any, c: Any) -> float:
            return float(c[0]) * float(z[1])

        id_truth_full = np.column_stack([q_true, qdot_true, qddot_true, eta_visc_true])

    # Run library DPLR-UT (full augmented UT since dim <= 16)
    uq = dplr_ut_uq(
        trajectory=trajectory,
        step_fn=step_fn,
        c_mean=c_mean,
        Sigma_c=Sigma_c,
        P0_z=np.zeros((2, 2), dtype=np.float64),
        Q_z=np.zeros((2, 2), dtype=np.float64),
        rank=None,
        alpha=1.0,
        beta=2.0,
        kappa=0.0,
        max_var=max_var,
        derived_fns={"qddot": qddot_fn, "eta": eta_fn},
    )

    # Sample exact same MC coefficients as prognosis_runner.particle_rollout_batched
    c_particles = _sample_mc_coefficients_batched(
        c_mean=c_mean,
        Sigma_c=Sigma_c,
        n_particles=n_particles,
        batch_size=100,
        seed=seed,
        sample_mvn_fn=_sample_mvn,
    )
    if case == "unknown_mu_decoupled":
        mc_state, mc_qddot, mc_eta = _mc_rollout_vectorized_unknown_mu(
            z0=trajectory[0],
            c_particles=c_particles,
            tau_k=tau_k,
            tau_half=tau_half,
            tau_next=tau_next,
            prog_tau=prog_tau,
            branch_s_ref=branch_s_roll,
            dt=dt,
            A=A,
            C=C,
            D=D,
        )
    else:
        mc_state, mc_qddot, mc_eta = _mc_rollout_vectorized_known_mu(
            z0=trajectory[0],
            c_particles=c_particles,
            prog_tau=prog_tau,
            dt=dt,
            A=A,
            C=C,
            D=D,
            mu_val=mu_true,
        )

    mc_verify_max_err = float("nan")
    if verify_mc and seed == 0:
        # Cross-check first 5 particles against codyna.model.inferrer.particle_rollout_prognosis
        child0 = np.random.SeedSequence(int(seed)).spawn(5)[0]
        s0 = int(child0.generate_state(1)[0])
        ref_mc = particle_rollout_prognosis(
            z0_mean=trajectory[0],
            P0_z=np.zeros((2, 2), dtype=np.float64),
            c_mean=c_mean,
            Sigma_c=Sigma_c,
            step_fn=step_fn,
            n_steps=n_steps,
            Q_z=np.zeros((2, 2), dtype=np.float64),
            derived_fns={"qddot": qddot_fn, "eta": eta_fn},
            n_particles=5,
            seed=s0,
            show_progress=False,
        )
        # Re-run vectorized on exact ref_mc["samples_coeff"] to check solver parity
        if case == "unknown_mu_decoupled":
            v_st, v_qdd, v_eta = _mc_rollout_vectorized_unknown_mu(
                z0=trajectory[0],
                c_particles=ref_mc["samples_coeff"],
                tau_k=tau_k,
                tau_half=tau_half,
                tau_next=tau_next,
                prog_tau=prog_tau,
                branch_s_ref=branch_s_roll,
                dt=dt,
                A=A,
                C=C,
                D=D,
            )
        else:
            v_st, v_qdd, v_eta = _mc_rollout_vectorized_known_mu(
                z0=trajectory[0],
                c_particles=ref_mc["samples_coeff"],
                prog_tau=prog_tau,
                dt=dt,
                A=A,
                C=C,
                D=D,
                mu_val=mu_true,
            )
        mc_verify_max_err = float(
            max(
                np.max(np.abs(v_st - ref_mc["samples_state"])),
                np.max(np.abs(v_qdd - ref_mc["samples_derived"]["qddot"])),
                np.max(np.abs(v_eta - ref_mc["samples_derived"]["eta"])),
            )
        )

    # Nominal derived outputs (matching prognosis_runner._source_nominal)
    nom_q = trajectory[:, 0]
    nom_qdot = trajectory[:, 1]
    nom_qddot = np.asarray(
        [qddot_fn(k, trajectory[k], c_mean) for k in range(n_steps)], dtype=np.float64
    )
    nom_eta = np.asarray(
        [eta_fn(k, trajectory[k], c_mean) for k in range(n_steps)], dtype=np.float64
    )

    ut_q = np.asarray(uq["ut_mean_state"], dtype=np.float64)[:, 0]
    ut_qdot = np.asarray(uq["ut_mean_state"], dtype=np.float64)[:, 1]
    ut_qddot = np.asarray(uq["mean_derived"]["qddot"], dtype=np.float64)
    ut_eta = np.asarray(uq["mean_derived"]["eta"], dtype=np.float64)
    ut_q_sd = np.asarray(uq["std_state"], dtype=np.float64)[:, 0]
    ut_qdot_sd = np.asarray(uq["std_state"], dtype=np.float64)[:, 1]
    ut_qddot_sd = np.asarray(uq["std_derived"]["qddot"], dtype=np.float64)
    ut_eta_sd = np.asarray(uq["std_derived"]["eta"], dtype=np.float64)

    mc_mean_q = np.mean(mc_state[:, :, 0], axis=0)
    mc_mean_qdot = np.mean(mc_state[:, :, 1], axis=0)
    mc_mean_qddot = np.mean(mc_qddot, axis=0)
    mc_mean_eta = np.mean(mc_eta, axis=0)

    pq_true, pqdot_true, pqddot_true, peta_true = (
        prog_truth[:, 0],
        prog_truth[:, 1],
        prog_truth[:, 2],
        prog_truth[:, 3],
    )

    # Basis 1: archived July 2026 prognosis_runner scales = std(id_truth_full)
    id_std_q = float(np.std(id_truth_full[:, 0]))
    id_std_qdot = float(np.std(id_truth_full[:, 1]))
    id_std_qddot = float(np.std(id_truth_full[:, 2]))
    id_std_eta = float(np.std(id_truth_full[:, 3]))

    prog_nom_state_nrmse_id_std = float(
        np.mean([
            _nrmse_fixed(nom_q, pq_true, id_std_q),
            _nrmse_fixed(nom_qdot, pqdot_true, id_std_qdot),
            _nrmse_fixed(nom_qddot, pqddot_true, id_std_qddot),
        ])
    )
    prog_nom_eta_nrmse_id_std = _nrmse_fixed(nom_eta, peta_true, id_std_eta)
    prog_ut_state_nrmse_id_std = float(
        np.mean([
            _nrmse_fixed(ut_q, pq_true, id_std_q),
            _nrmse_fixed(ut_qdot, pqdot_true, id_std_qdot),
            _nrmse_fixed(ut_qddot, pqddot_true, id_std_qddot),
        ])
    )
    prog_ut_eta_nrmse_id_std = _nrmse_fixed(ut_eta, peta_true, id_std_eta)
    prog_mc_state_nrmse_id_std = float(
        np.mean([
            _nrmse_fixed(mc_mean_q, pq_true, id_std_q),
            _nrmse_fixed(mc_mean_qdot, pqdot_true, id_std_qdot),
            _nrmse_fixed(mc_mean_qddot, pqddot_true, id_std_qddot),
        ])
    )
    prog_mc_eta_nrmse_id_std = _nrmse_fixed(mc_mean_eta, peta_true, id_std_eta)

    # Basis 2: Eq. (eq:nrmse) L2-norm-ratio on prog_truth (current prognosis_runner.py)
    prog_nom_state_nrmse_l2 = float(
        np.mean([
            _nrmse_l2(nom_q, pq_true),
            _nrmse_l2(nom_qdot, pqdot_true),
            _nrmse_l2(nom_qddot, pqddot_true),
        ])
    )
    prog_nom_eta_nrmse_l2 = _nrmse_l2(nom_eta, peta_true)
    prog_ut_state_nrmse_l2 = float(
        np.mean([
            _nrmse_l2(ut_q, pq_true),
            _nrmse_l2(ut_qdot, pqdot_true),
            _nrmse_l2(ut_qddot, pqddot_true),
        ])
    )
    prog_ut_eta_nrmse_l2 = _nrmse_l2(ut_eta, peta_true)
    prog_mc_state_nrmse_l2 = float(
        np.mean([
            _nrmse_l2(mc_mean_q, pq_true),
            _nrmse_l2(mc_mean_qdot, pqdot_true),
            _nrmse_l2(mc_mean_qddot, pqddot_true),
        ])
    )
    prog_mc_eta_nrmse_l2 = _nrmse_l2(mc_mean_eta, peta_true)

    # CRPS (unnormalised: Gaussian marginal for DPLR-UT, empirical ensemble for MC-500)
    prog_ut_state_crps = float(
        np.mean([
            crps_gaussian(ut_q, ut_q_sd, pq_true),
            crps_gaussian(ut_qdot, ut_qdot_sd, pqdot_true),
            crps_gaussian(ut_qddot, ut_qddot_sd, pqddot_true),
        ])
    )
    prog_ut_eta_crps = float(crps_gaussian(ut_eta, ut_eta_sd, peta_true))
    prog_mc_state_crps = float(
        np.mean([
            crps_ensemble(mc_state[:, :, 0], pq_true),
            crps_ensemble(mc_state[:, :, 1], pqdot_true),
            crps_ensemble(mc_qddot, pqddot_true),
        ])
    )
    prog_mc_eta_crps = float(crps_ensemble(mc_eta, peta_true))
    prog_seconds = perf_counter() - t_prog0
    total_seconds = perf_counter() - t_start

    losses_arr = np.asarray(losses, dtype=np.float64)
    row = {
        "case": case,
        "seed": seed,
        "train_idx": train_idx,
        "n_steps": n_steps,
        "R_qddot": R_qddot,
        "R_row2": R_row2,
        # Identification state metrics
        "id_state_nrmse_train_std": id_state_nrmse_train_std,
        "id_q_nrmse_train_std": q_nrmse_ts,
        "id_qdot_nrmse_train_std": qdot_nrmse_ts,
        "id_qddot_nrmse_train_std": qddot_nrmse_ts,
        "id_state_nrmse_l2": id_state_nrmse_l2,
        "id_q_nrmse_l2": q_nrmse_l2,
        "id_qdot_nrmse_l2": qdot_nrmse_l2,
        "id_qddot_nrmse_l2": qddot_nrmse_l2,
        "id_q_rmse": q_rmse,
        "id_qdot_rmse": qdot_rmse,
        "id_qddot_rmse": qddot_rmse,
        "id_state_crps": id_state_crps,
        # Identification primary ablation_runner-compatible eta metrics
        "id_eta_nrmse_train_std": id_eta_nrmse_train_std,
        "id_eta_nrmse_l2": id_eta_nrmse_l2,
        "id_eta_crps": id_eta_crps,
        "id_eta_rmse": id_eta_rmse,
        # Unknown-mu latent target breakdown
        "id_eta_tot_nrmse_train_std": id_eta_tot_nrmse_train_std,
        "id_eta_tot_nrmse_l2": id_eta_tot_nrmse_l2,
        "id_eta_tot_crps": id_eta_tot_crps,
        "id_eta_tot_rmse": id_eta_tot_rmse,
        "id_eta_visc_ols_nrmse_train_std": id_eta_visc_ols_nrmse_train_std,
        "id_eta_visc_ols_nrmse_l2": id_eta_visc_ols_nrmse_l2,
        "id_eta_visc_ols_crps": id_eta_visc_ols_crps,
        "id_eta_visc_ols_rmse": id_eta_visc_ols_rmse,
        "id_eta_visc_msep_nrmse_train_std": id_eta_visc_msep_nrmse_train_std,
        "id_eta_visc_msep_nrmse_l2": id_eta_visc_msep_nrmse_l2,
        "id_eta_visc_msep_crps": id_eta_visc_msep_crps,
        "id_eta_visc_msep_rmse": id_eta_visc_msep_rmse,
        "id_eta_map_nrmse_train_std": id_eta_map_nrmse_train_std,
        "id_eta_map_nrmse_l2": id_eta_map_nrmse_l2,
        "id_eta_map_crps": id_eta_map_crps,
        # Mapper parameters
        "mu_hat_mapper": mu_hat,
        "mu_sd_mapper": mu_sd,
        "B_hat_mapper": B_hat,
        "B_sd_mapper": B_sd,
        "mu_hat_ols": mu_hat_ols,
        "mu_sd_ols": mu_sd_ols,
        "mapper_active_terms": active_terms,
        # Prognosis metrics (both id_std and L2 eq:nrmse bases)
        "prog_nom_state_nrmse_id_std": prog_nom_state_nrmse_id_std,
        "prog_nom_eta_nrmse_id_std": prog_nom_eta_nrmse_id_std,
        "prog_ut_state_nrmse_id_std": prog_ut_state_nrmse_id_std,
        "prog_ut_eta_nrmse_id_std": prog_ut_eta_nrmse_id_std,
        "prog_mc_state_nrmse_id_std": prog_mc_state_nrmse_id_std,
        "prog_mc_eta_nrmse_id_std": prog_mc_eta_nrmse_id_std,
        "prog_nom_state_nrmse_l2": prog_nom_state_nrmse_l2,
        "prog_nom_eta_nrmse_l2": prog_nom_eta_nrmse_l2,
        "prog_ut_state_nrmse_l2": prog_ut_state_nrmse_l2,
        "prog_ut_eta_nrmse_l2": prog_ut_eta_nrmse_l2,
        "prog_mc_state_nrmse_l2": prog_mc_state_nrmse_l2,
        "prog_mc_eta_nrmse_l2": prog_mc_eta_nrmse_l2,
        "prog_ut_state_crps": prog_ut_state_crps,
        "prog_ut_eta_crps": prog_ut_eta_crps,
        "prog_mc_state_crps": prog_mc_state_crps,
        "prog_mc_eta_crps": prog_mc_eta_crps,
        "mc_verify_max_err": mc_verify_max_err,
        "loss_final": float(losses_arr[-1]),
        "id_seconds": id_seconds,
        "map_seconds": map_seconds,
        "prog_seconds": prog_seconds,
        "total_seconds": total_seconds,
    }
    print(
        f"[{case:20s} seed={seed}] "
        f"ID(train-std): state={id_state_nrmse_train_std:.4f}, eta={id_eta_nrmse_train_std:.4f}, "
        f"crps={id_eta_crps:.3f} | "
        f"ID(L2): state={id_state_nrmse_l2:.4f} | "
        f"mapper: mu={mu_hat:.4f}, B={B_hat:.4f} ({active_terms}) | "
        f"PROG: nom_st(id_std)={prog_nom_state_nrmse_id_std:.4f}, nom_st(L2)={prog_nom_state_nrmse_l2:.4f}, "
        f"ut_crps={prog_ut_state_crps:.3f}, mc_crps={prog_mc_state_crps:.3f} "
        f"(id={id_seconds:.1f}s map={map_seconds:.1f}s prog={prog_seconds:.1f}s"
        + (f" mc_err={mc_verify_max_err:.2e}" if np.isfinite(mc_verify_max_err) else "")
        + ")",
        flush=True,
    )
    return row


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    skip = {"case", "seed", "train_idx", "n_steps", "mapper_active_terms", "mc_verify_max_err"}
    metric_cols = [k for k in rows[0].keys() if k not in skip]
    out: list[dict[str, Any]] = []
    for case in CASES:
        crows = [r for r in rows if r["case"] == case]
        if not crows:
            continue
        rec: dict[str, Any] = {
            "case": case,
            "n_seeds": len(crows),
            "mapper_active_terms_all": ";".join(str(r["mapper_active_terms"]) for r in crows),
        }
        for col in metric_cols:
            vals = np.array([float(r[col]) for r in crows], dtype=np.float64)
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                rec[f"{col}_mean"] = float("nan")
                rec[f"{col}_std"] = float("nan")
            else:
                rec[f"{col}_mean"] = float(np.mean(finite))
                rec[f"{col}_std"] = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="Path to CoDyna repo root.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--cases", type=str, nargs="+", default=list(CASES))
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--n-particles", type=int, default=500)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--verify-mc",
        action="store_true",
        default=True,
        help="Verify vectorized MC solver parity on seed 0 against particle_rollout_prognosis.",
    )
    args = parser.parse_args(argv)

    repo = _resolve_repo(args.repo)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [
        (str(repo), case, seed, args.iterations, args.n_particles, args.verify_mc)
        for case in args.cases
        for seed in args.seeds
    ]
    n_proc = max(1, min(args.workers, len(tasks)))
    t0 = perf_counter()
    print(f"Repo: {repo}", flush=True)
    print(
        f"Running {len(tasks)} fits ({len(args.cases)} cases x {len(args.seeds)} seeds, "
        f"iterations={args.iterations}, n_particles={args.n_particles}) with {n_proc} workers...",
        flush=True,
    )

    if n_proc == 1:
        rows = [_run_one(task) for task in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_proc) as pool:
            rows = list(pool.imap_unordered(_run_one, tasks))

    case_order = {c: i for i, c in enumerate(CASES)}
    rows.sort(key=lambda r: (case_order.get(r["case"], 99), int(r["seed"])))

    rep_path = out_dir / "replicates.csv"
    with rep_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = _summarize(rows)
    sum_path = out_dir / "summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nCompleted {len(rows)} runs in {perf_counter() - t0:.1f}s.", flush=True)
    for s in summary_rows:
        print(
            f"{s['case']:20s} (n={s['n_seeds']}): "
            f"ID(train-std) state={s['id_state_nrmse_train_std_mean']:.4f}+/-{s['id_state_nrmse_train_std_std']:.4f}, "
            f"eta={s['id_eta_nrmse_train_std_mean']:.4f}+/-{s['id_eta_nrmse_train_std_std']:.4f}, "
            f"crps={s['id_eta_crps_mean']:.3f}+/-{s['id_eta_crps_std']:.3f} | "
            f"ID(L2) state={s['id_state_nrmse_l2_mean']:.4f}+/-{s['id_state_nrmse_l2_std']:.4f} | "
            f"mu={s['mu_hat_mapper_mean']:.4f}+/-{s['mu_hat_mapper_std']:.4f}, "
            f"B={s['B_hat_mapper_mean']:.4f}+/-{s['B_hat_mapper_std']:.4f} | "
            f"PROG(id_std) st={s['prog_nom_state_nrmse_id_std_mean']:.4f}+/-{s['prog_nom_state_nrmse_id_std_std']:.4f}, "
            f"eta={s['prog_nom_eta_nrmse_id_std_mean']:.4f}+/-{s['prog_nom_eta_nrmse_id_std_std']:.4f} | "
            f"PROG(L2) st={s['prog_nom_state_nrmse_l2_mean']:.4f}+/-{s['prog_nom_state_nrmse_l2_std']:.4f}, "
            f"eta={s['prog_nom_eta_nrmse_l2_mean']:.4f}+/-{s['prog_nom_eta_nrmse_l2_std']:.4f} | "
            f"CRPS ut={s['prog_ut_state_crps_mean']:.3f}+/-{s['prog_ut_state_crps_std']:.3f}, "
            f"mc={s['prog_mc_state_crps_mean']:.3f}+/-{s['prog_mc_state_crps_std']:.3f}",
            flush=True,
        )
    print(f"Wrote {rep_path} and {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
