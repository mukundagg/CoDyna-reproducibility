#!/usr/bin/env python3
"""Paired comparison of decoupled vs. coupled measurement row for unknown-mu Coulomb friction.

Compares on the exact same dataset (codyna/experiments/datasets/dupont_sdof.csv),
seeds 0-4, and final-20% scoring window (indices 3200:4000):

  1. decoupled_v3 (Codyna_v3.tex Eq. eq:dupont_H_unknown_mu & dupont_unknown_mu.py):
       y = [qddot_meas, tau_meas - A * qddot_meas]
       H = [[0, 0, 1, 0], [0, 0, 0, 1]]
       R = diag(10 * max(sigma_qddot, 1e-6)^2, A^2 * sigma_qddot^2 + 1e-8)

  2. coupled_row (colleague draft & codyna/experiments/ablations/ablation_runner.py):
       y = [qddot_meas, tau_meas]
       H = [[0, 0, 1, 0], [0, 0, A, 1]]
       R = diag(10 * max(sigma_qddot, 1e-6)^2, 1e-8)

Reports both:
  - L2-norm NRMSE (||x_hat - x||_2 / ||x||_2 on the scored window 3200:4000, Codyna_v3.tex Eq. eq:nrmse)
  - Train-std NRMSE (RMSE on 3200:4000 divided by std(x[:3200]), matching ablation_runner.py)
along with per-component RMSE/NRMSE, state CRPS, latent total-force CRPS, and the
ablation_runner.py viscous-residual OLS diagnostic.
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
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "coulomb_coupled_row"
SEEDS = (0, 1, 2, 3, 4)
VARIANTS = ("decoupled_v3", "coupled_row")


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
    return float(np.sqrt(np.mean((np.asarray(pred, dtype=np.float64) - np.asarray(true, dtype=np.float64)) ** 2)))


def _nrmse_l2(pred: np.ndarray, true: np.ndarray) -> float:
    """Codyna_v3.tex Eq. (eq:nrmse): ||x_hat - x||_2 / ||x||_2."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(true, dtype=np.float64).ravel()
    return float(np.linalg.norm(p - t) / max(float(np.linalg.norm(t)), 1e-12))


def _nrmse_fixed(pred: np.ndarray, true: np.ndarray, scale: float) -> float:
    """ablation_runner.py NRMSE: RMSE(pred, true) / std(true[:train_idx])."""
    return _rmse(pred, true) / max(float(scale), 1e-12)


def _crps_gaussian(mu: np.ndarray, std: np.ndarray, true: np.ndarray) -> float:
    """Codyna_v3.tex Eq. (eq:crps): mean Gaussian CRPS."""
    from scipy.special import erf

    mu_a = np.asarray(mu, dtype=np.float64).ravel()
    std_a = np.maximum(np.asarray(std, dtype=np.float64).ravel(), 1e-12)
    true_a = np.asarray(true, dtype=np.float64).ravel()
    z = (true_a - mu_a) / std_a
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    crps = std_a * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def _run_one(task: tuple[str, str, int, int]) -> dict[str, Any]:
    repo_str, variant, seed, iterations = task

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

    from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
    from codyna.library.builder import ComponentLibrary
    from codyna.model.decoder import Decoder
    from codyna.model.inferrer import InferenceModel

    random.seed(seed)
    np.random.seed(seed)
    started = perf_counter()

    csv_path = repo / "codyna" / "experiments" / "datasets" / "dupont_sdof.csv"
    df = pd.read_csv(csv_path)

    A, B, C, D, mu_true = 1.0, 2.0, 0.3, 2.0, 0.5
    t = df["t"].to_numpy(dtype=np.float64)
    dt = float(t[1] - t[0])
    n_steps = len(t)
    train_idx = int(0.8 * n_steps)  # 3200 of 4000

    q_true = df["id_q"].to_numpy(dtype=np.float64)
    qdot_true = df["id_qdot"].to_numpy(dtype=np.float64)
    qddot_true = df["id_qddot"].to_numpy(dtype=np.float64)
    eta_visc_true = df["id_eta"].to_numpy(dtype=np.float64)
    qddot_meas = df["id_qddot_meas"].to_numpy(dtype=np.float64)
    tau_meas = df["id_tau_meas"].to_numpy(dtype=np.float64)

    friction_basis_true = np.abs(C * qddot_true + D) * np.sign(qdot_true)
    eta_tot_true = eta_visc_true + mu_true * friction_basis_true

    qddot_noise_std = float(np.std(qddot_meas - qddot_true))
    R_qddot = float(10.0 * max(qddot_noise_std, 1e-6) ** 2)

    if variant == "decoupled_v3":
        y_meas = np.column_stack([qddot_meas, tau_meas - A * qddot_meas])
        H_id = jnp.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=jnp.float64,
        )
        R_row2 = float(A**2 * qddot_noise_std**2 + 1e-8)
    elif variant == "coupled_row":
        y_meas = np.column_stack([qddot_meas, tau_meas])
        H_id = jnp.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, float(A), 1.0],
            ],
            dtype=jnp.float64,
        )
        R_row2 = 1e-8
    else:
        raise ValueError(f"Unknown variant: {variant}")

    R_id = jnp.diag(jnp.array([R_qddot, R_row2], dtype=jnp.float64))
    y_train = jnp.array(y_meas[:train_idx], dtype=jnp.float64)[None]
    y_full = jnp.array(y_meas, dtype=jnp.float64)[None]

    eta_total0 = float(tau_meas[0] - A * qddot_true[0])
    x0_id = jnp.array(
        [q_true[0], qdot_true[0], qddot_true[0], eta_total0],
        dtype=jnp.float64,
    ).reshape(4, 1)
    P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-15

    lib = ComponentLibrary.from_regularities(
        regularities=[2, 0], dt=dt, component_type="matern"
    )
    kf = SquareRootKalmanFilterSmoother()
    dec = Decoder(kf=kf, library=lib, H=H_id, h=None, R=R_id)
    mdl = InferenceModel(decoder=dec, rng_seed=seed, rank=8)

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

    mean_full = np.asarray(result.mean[0], dtype=np.float64)  # (4000, 4)
    cov_full = np.asarray(result.cov[0], dtype=np.float64)    # (4000, 4, 4)
    std_full = np.sqrt(np.maximum(np.diagonal(cov_full, axis1=1, axis2=2), 1e-24))

    # Final 20% scoring window: indices train_idx:n_steps (3200:4000)
    sl = slice(train_idx, n_steps)
    q_hat, qdot_hat, qddot_hat, eta_tot_hat = (
        mean_full[sl, 0],
        mean_full[sl, 1],
        mean_full[sl, 2],
        mean_full[sl, 3],
    )
    q_sd, qdot_sd, qddot_sd, eta_tot_sd = (
        std_full[sl, 0],
        std_full[sl, 1],
        std_full[sl, 2],
        std_full[sl, 3],
    )

    # 1. Raw RMSEs on scored window
    q_rmse = _rmse(q_hat, q_true[sl])
    qdot_rmse = _rmse(qdot_hat, qdot_true[sl])
    qddot_rmse = _rmse(qddot_hat, qddot_true[sl])
    eta_tot_rmse = _rmse(eta_tot_hat, eta_tot_true[sl])

    # 2. Codyna_v3.tex Eq. (eq:nrmse): ||x_hat - x||_2 / ||x||_2 on scored window
    q_nrmse_l2 = _nrmse_l2(q_hat, q_true[sl])
    qdot_nrmse_l2 = _nrmse_l2(qdot_hat, qdot_true[sl])
    qddot_nrmse_l2 = _nrmse_l2(qddot_hat, qddot_true[sl])
    state_nrmse_l2 = float(np.mean([q_nrmse_l2, qdot_nrmse_l2, qddot_nrmse_l2]))
    eta_tot_nrmse_l2 = _nrmse_l2(eta_tot_hat, eta_tot_true[sl])

    # 3. ablation_runner.py NRMSE: RMSE(scored window) / std(train window)
    q_scale = float(np.std(q_true[:train_idx]))
    qdot_scale = float(np.std(qdot_true[:train_idx]))
    qddot_scale = float(np.std(qddot_true[:train_idx]))
    eta_tot_scale = float(np.std(eta_tot_true[:train_idx]))
    eta_visc_scale = float(np.std(eta_visc_true[:train_idx]))

    q_nrmse_train_std = _nrmse_fixed(q_hat, q_true[sl], q_scale)
    qdot_nrmse_train_std = _nrmse_fixed(qdot_hat, qdot_true[sl], qdot_scale)
    qddot_nrmse_train_std = _nrmse_fixed(qddot_hat, qddot_true[sl], qddot_scale)
    state_nrmse_train_std = float(
        np.mean([q_nrmse_train_std, qdot_nrmse_train_std, qddot_nrmse_train_std])
    )
    eta_tot_nrmse_train_std = _nrmse_fixed(eta_tot_hat, eta_tot_true[sl], eta_tot_scale)

    # 4. Gaussian CRPS on scored window
    q_crps = _crps_gaussian(q_hat, q_sd, q_true[sl])
    qdot_crps = _crps_gaussian(qdot_hat, qdot_sd, qdot_true[sl])
    qddot_crps = _crps_gaussian(qddot_hat, qddot_sd, qddot_true[sl])
    state_crps = float(np.mean([q_crps, qdot_crps, qddot_crps]))
    eta_tot_crps = _crps_gaussian(eta_tot_hat, eta_tot_sd, eta_tot_true[sl])

    # 5. ablation_runner.py viscous-residual OLS separation check (lines 1346-1368)
    friction_basis_hat = np.abs(C * mean_full[:, 2] + D) * np.sign(mean_full[:, 1])
    resid_train = mean_full[:train_idx, 3] - B * mean_full[:train_idx, 1]
    design_train = friction_basis_hat[:train_idx]
    mu_hat_ols = float(np.linalg.lstsq(design_train[:, None], resid_train, rcond=None)[0][0])
    mu_resid = resid_train - mu_hat_ols * design_train
    mu_std_ols = float(
        np.sqrt(np.sum(mu_resid**2) / max(train_idx - 1, 1) / max(np.sum(design_train**2), 1e-12))
    )
    eta_visc_hat = mean_full[:, 3] - mu_hat_ols * friction_basis_hat
    eta_visc_sd = np.sqrt(std_full[:, 3] ** 2 + friction_basis_hat**2 * mu_std_ols**2)
    eta_visc_ols_nrmse_train_std = _nrmse_fixed(eta_visc_hat[sl], eta_visc_true[sl], eta_visc_scale)
    eta_visc_ols_nrmse_l2 = _nrmse_l2(eta_visc_hat[sl], eta_visc_true[sl])
    eta_visc_ols_crps = _crps_gaussian(eta_visc_hat[sl], eta_visc_sd[sl], eta_visc_true[sl])

    losses_arr = np.asarray(losses, dtype=np.float64)
    row = {
        "variant": variant,
        "seed": seed,
        "train_idx": train_idx,
        "n_steps": n_steps,
        "R_qddot": R_qddot,
        "R_row2": R_row2,
        "state_nrmse_l2": state_nrmse_l2,
        "q_nrmse_l2": q_nrmse_l2,
        "qdot_nrmse_l2": qdot_nrmse_l2,
        "qddot_nrmse_l2": qddot_nrmse_l2,
        "eta_tot_nrmse_l2": eta_tot_nrmse_l2,
        "state_nrmse_train_std": state_nrmse_train_std,
        "q_nrmse_train_std": q_nrmse_train_std,
        "qdot_nrmse_train_std": qdot_nrmse_train_std,
        "qddot_nrmse_train_std": qddot_nrmse_train_std,
        "eta_tot_nrmse_train_std": eta_tot_nrmse_train_std,
        "q_rmse": q_rmse,
        "qdot_rmse": qdot_rmse,
        "qddot_rmse": qddot_rmse,
        "eta_tot_rmse": eta_tot_rmse,
        "state_crps": state_crps,
        "q_crps": q_crps,
        "qdot_crps": qdot_crps,
        "qddot_crps": qddot_crps,
        "eta_tot_crps": eta_tot_crps,
        "mu_hat_ols": mu_hat_ols,
        "eta_visc_ols_nrmse_train_std": eta_visc_ols_nrmse_train_std,
        "eta_visc_ols_nrmse_l2": eta_visc_ols_nrmse_l2,
        "eta_visc_ols_crps": eta_visc_ols_crps,
        "loss_final": float(losses_arr[-1]),
        "seconds": perf_counter() - started,
    }
    print(
        f"[{variant:12s} seed={seed}] "
        f"state_nrmse_l2={state_nrmse_l2:.4f} (q={q_nrmse_l2:.4f}, qd={qdot_nrmse_l2:.4f}, qdd={qddot_nrmse_l2:.4f}) | "
        f"state_nrmse_train_std={state_nrmse_train_std:.4f} | "
        f"eta_tot_nrmse_l2={eta_tot_nrmse_l2:.4f} | "
        f"state_crps={state_crps:.3f} | eta_visc_ols_crps={eta_visc_ols_crps:.3f} | "
        f"{row['seconds']:.1f}s",
        flush=True,
    )
    return row


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metric_cols = [
        "state_nrmse_l2",
        "q_nrmse_l2",
        "qdot_nrmse_l2",
        "qddot_nrmse_l2",
        "eta_tot_nrmse_l2",
        "state_nrmse_train_std",
        "q_nrmse_train_std",
        "qdot_nrmse_train_std",
        "qddot_nrmse_train_std",
        "eta_tot_nrmse_train_std",
        "q_rmse",
        "qdot_rmse",
        "qddot_rmse",
        "eta_tot_rmse",
        "state_crps",
        "eta_tot_crps",
        "mu_hat_ols",
        "eta_visc_ols_nrmse_train_std",
        "eta_visc_ols_nrmse_l2",
        "eta_visc_ols_crps",
        "loss_final",
        "seconds",
    ]
    out: list[dict[str, Any]] = []
    for variant in VARIANTS:
        vrows = [r for r in rows if r["variant"] == variant]
        if not vrows:
            continue
        rec: dict[str, Any] = {"variant": variant, "n_seeds": len(vrows)}
        for col in metric_cols:
            vals = np.array([float(r[col]) for r in vrows], dtype=np.float64)
            rec[f"{col}_mean"] = float(np.mean(vals))
            rec[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out.append(rec)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=None, help="Path to CoDyna repo root.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)

    repo = _resolve_repo(args.repo)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(str(repo), variant, seed, args.iterations) for variant in VARIANTS for seed in args.seeds]
    n_proc = max(1, min(args.workers, len(tasks)))
    t0 = perf_counter()
    print(f"Repo: {repo}", flush=True)
    print(f"Running {len(tasks)} fits (2 variants x {len(args.seeds)} seeds, iterations={args.iterations}) with {n_proc} workers...", flush=True)

    if n_proc == 1:
        rows = [_run_one(task) for task in tasks]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_proc) as pool:
            rows = list(pool.imap_unordered(_run_one, tasks))

    variant_order = {v: i for i, v in enumerate(VARIANTS)}
    rows.sort(key=lambda r: (variant_order[r["variant"]], int(r["seed"])))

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
            f"{s['variant']:12s} (n={s['n_seeds']}): "
            f"state_nrmse_l2={s['state_nrmse_l2_mean']:.4f}+/-{s['state_nrmse_l2_std']:.4f} | "
            f"state_nrmse_train_std={s['state_nrmse_train_std_mean']:.4f}+/-{s['state_nrmse_train_std_std']:.4f} | "
            f"eta_tot_nrmse_l2={s['eta_tot_nrmse_l2_mean']:.4f}+/-{s['eta_tot_nrmse_l2_std']:.4f} | "
            f"state_crps={s['state_crps_mean']:.3f}+/-{s['state_crps_std']:.3f} | "
            f"eta_visc_ols_nrmse_train_std={s['eta_visc_ols_nrmse_train_std_mean']:.4f}+/-{s['eta_visc_ols_nrmse_train_std_std']:.4f} | "
            f"eta_visc_ols_crps={s['eta_visc_ols_crps_mean']:.3f}+/-{s['eta_visc_ols_crps_std']:.3f}",
            flush=True,
        )
    print(f"Wrote {rep_path} and {sum_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
