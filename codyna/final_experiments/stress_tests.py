#!/usr/bin/env python3
"""Stress-test sweeps for the Coulomb (Dupont SDOF) identification pipeline.

Sweeps (5 seeds each, seeds 0..4):
1. Observation noise multiplier: 0.5x, 1x, 2x, 4x baseline (5% of std(qddot)).
2. Sensor sparsity: keep every 1, 2, 4, 8 samples (other timesteps masked as NaN).
3. Misspecified symbolic library: true Coulomb sign term removed from mapper.

Uses the codyna library directly (InferenceModel, Decoder,
SquareRootKalmanFilterSmoother, ComponentLibrary, MaternComponent, MappingModel)
matching codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("MPLBACKEND", "Agg")

DEFAULT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "stress_tests"

# Physical constants from dupont_unknown_mu.py
A = 1.0
B_TRUE = 2.0
C = 0.3
D = 2.0
MU_TRUE = 0.5
BASE_NOISE_FRAC = 0.05
SVI_ITERATIONS = 1500
NOISE_SEED_BASE = 20261122
COULOMB_CASE_INDEX = 0

# Unique inference configurations (baseline 1x/stride=1 is shared across sweeps)
INFERENCE_CONFIGS: list[dict[str, Any]] = [
    {"config_id": "noise_0.5x", "noise_mult": 0.5, "keep_every": 1},
    {"config_id": "baseline_1x_stride1", "noise_mult": 1.0, "keep_every": 1},
    {"config_id": "noise_2x", "noise_mult": 2.0, "keep_every": 1},
    {"config_id": "noise_4x", "noise_mult": 4.0, "keep_every": 1},
    {"config_id": "sparsity_2", "noise_mult": 1.0, "keep_every": 2},
    {"config_id": "sparsity_4", "noise_mult": 1.0, "keep_every": 4},
    {"config_id": "sparsity_8", "noise_mult": 1.0, "keep_every": 8},
]

# Reporting rows in summary.csv (ordered by sweep)
SWEEP_SPECS: list[dict[str, Any]] = [
    {"sweep": "noise", "condition": "noise_0.5x", "config_id": "noise_0.5x", "noise_mult": 0.5, "keep_every": 1, "library": "specified"},
    {"sweep": "noise", "condition": "noise_1x", "config_id": "baseline_1x_stride1", "noise_mult": 1.0, "keep_every": 1, "library": "specified"},
    {"sweep": "noise", "condition": "noise_2x", "config_id": "noise_2x", "noise_mult": 2.0, "keep_every": 1, "library": "specified"},
    {"sweep": "noise", "condition": "noise_4x", "config_id": "noise_4x", "noise_mult": 4.0, "keep_every": 1, "library": "specified"},
    {"sweep": "sparsity", "condition": "sparsity_1", "config_id": "baseline_1x_stride1", "noise_mult": 1.0, "keep_every": 1, "library": "specified"},
    {"sweep": "sparsity", "condition": "sparsity_2", "config_id": "sparsity_2", "noise_mult": 1.0, "keep_every": 2, "library": "specified"},
    {"sweep": "sparsity", "condition": "sparsity_4", "config_id": "sparsity_4", "noise_mult": 1.0, "keep_every": 4, "library": "specified"},
    {"sweep": "sparsity", "condition": "sparsity_8", "config_id": "sparsity_8", "noise_mult": 1.0, "keep_every": 8, "library": "specified"},
    {"sweep": "misspecified", "condition": "misspecified_no_sign", "config_id": "baseline_1x_stride1", "noise_mult": 1.0, "keep_every": 1, "library": "misspecified"},
]

REPLICATE_COLUMNS = (
    "config_id",
    "noise_mult",
    "keep_every",
    "library",
    "seed",
    "status",
    "n_obs",
    "generator_sd",
    "record_sd",
    "latent_nrmse",
    "nrmse_q",
    "nrmse_qdot",
    "nrmse_qddot",
    "nrmse_eta",
    "mu_in_library",
    "mu_true",
    "mu_est",
    "mu_abs_err",
    "mu_rel_err",
    "mu_cond_sd",
    "B_true",
    "B_est",
    "B_abs_err",
    "B_rel_err",
    "B_cond_sd",
    "eta_total_recon_nrmse",
    "support",
    "loss_final",
    "seconds",
    "error",
)

SUMMARY_COLUMNS = (
    "sweep",
    "condition",
    "noise_mult",
    "keep_every",
    "library",
    "n_seeds",
    "n_ok",
    "latent_nrmse_mean",
    "latent_nrmse_sd",
    "nrmse_q_mean",
    "nrmse_qdot_mean",
    "nrmse_qddot_mean",
    "nrmse_eta_mean",
    "mu_in_library",
    "mu_est_mean",
    "mu_est_sd",
    "mu_abs_err_mean",
    "mu_abs_err_sd",
    "mu_rel_err_mean",
    "mu_rel_err_sd",
    "B_est_mean",
    "B_est_sd",
    "B_abs_err_mean",
    "B_abs_err_sd",
    "B_rel_err_mean",
    "B_rel_err_sd",
    "support_rate_B",
    "eta_total_recon_nrmse_mean",
    "eta_total_recon_nrmse_sd",
    "median_wall_seconds",
)


def _ensure_codyna_imports(repo: Path):
    repo_str = str(repo.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    import jax

    jax.config.update("jax_enable_x64", True)
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Failed to enable JAX x64 mode.")

    import jax.numpy as jnp
    import numpy as np
    import pandas as pd

    from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
    from codyna.library.builder import ComponentLibrary
    from codyna.library.components.matern import MaternComponent
    from codyna.model.decoder import Decoder
    from codyna.model.inferrer import InferenceModel, PredictionResult
    from codyna.model.mapper import MappingModel
    from codyna.utils import metrics

    return (
        jnp,
        np,
        pd,
        SquareRootKalmanFilterSmoother,
        ComponentLibrary,
        MaternComponent,
        Decoder,
        InferenceModel,
        PredictionResult,
        MappingModel,
        metrics,
    )


def _make_mapper(MappingModel):
    return MappingModel(
        state_indices=[1],  # qdot for residual viscous term B*qdot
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


def run_single_config_seed(
    repo: Path,
    config_id: str,
    noise_mult: float,
    keep_every: int,
    seed: int,
    run_misspecified: bool = False,
) -> list[dict[str, Any]]:
    """Run one (config, seed) inference fit and mapper evaluation(s)."""
    (
        jnp,
        np,
        pd,
        SquareRootKalmanFilterSmoother,
        ComponentLibrary,
        MaternComponent,
        Decoder,
        InferenceModel,
        PredictionResult,
        MappingModel,
        metrics,
    ) = _ensure_codyna_imports(repo)

    started = perf_counter()
    random.seed(seed)
    np.random.seed(seed)

    csv_path = repo / "codyna" / "experiments" / "datasets" / "dupont_sdof.csv"
    df = pd.read_csv(csv_path)

    t_vec = df["t"].to_numpy(dtype=np.float64)
    dt = float(t_vec[1] - t_vec[0])
    N = len(t_vec)
    T = N * dt
    train_idx = int((0.8 * T) / dt)

    x_true = np.column_stack([df["id_q"], df["id_qdot"], df["id_qddot"]]).astype(np.float64)
    eta_true = df["id_eta"].to_numpy(dtype=np.float64)
    friction_basis_true = np.abs(C * x_true[:, 2] + D) * np.sign(x_true[:, 1])
    eta_total_true = eta_true + MU_TRUE * friction_basis_true
    truth_id = np.column_stack([x_true, eta_total_true])
    eta_total_std = float(np.std(eta_total_true))

    tau_meas = df["id_tau_meas"].to_numpy(dtype=np.float64)
    clean_a = x_true[:, 2]
    generator_sd = float(noise_mult * BASE_NOISE_FRAC * np.std(clean_a))

    noise_rng = np.random.default_rng(
        np.random.SeedSequence([NOISE_SEED_BASE, COULOMB_CASE_INDEX, seed])
    )
    noise = noise_rng.normal(0.0, generator_sd, clean_a.size)
    qddot_meas = clean_a + noise

    obs_mask = (np.arange(N) % keep_every) == 0
    n_obs = int(np.count_nonzero(obs_mask))
    qddot_noise_std = float(np.std((qddot_meas - clean_a)[obs_mask]))

    y_meas_id = np.column_stack([qddot_meas, tau_meas - A * qddot_meas]).astype(np.float64)
    if keep_every > 1:
        y_meas_id[~obs_mask, :] = np.nan

    y_train_id = jnp.array(y_meas_id[:train_idx], dtype=jnp.float64)

    R_qddot = float(10.0 * max(qddot_noise_std, 1e-6) ** 2)
    R_eta_total = float(A**2 * qddot_noise_std**2 + 1e-8)
    H_id = jnp.array(
        [
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=jnp.float64,
    )
    R_id = jnp.diag(jnp.array([R_qddot, R_eta_total], dtype=jnp.float64))
    x0_id = jnp.array(truth_id[0], dtype=jnp.float64).reshape(4, 1)
    P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-15

    def dupont_phi_fn(z):
        z = jnp.asarray(z)
        qdot = z[..., 1]
        qddot = z[..., 2]
        basis = jnp.abs(C * qddot + D) * jnp.sign(qdot)
        return basis[..., None]

    base_row: dict[str, Any] = {
        "config_id": config_id,
        "noise_mult": noise_mult,
        "keep_every": keep_every,
        "seed": seed,
        "n_obs": n_obs,
        "generator_sd": generator_sd,
        "record_sd": qddot_noise_std,
        "mu_true": MU_TRUE,
        "B_true": B_TRUE,
    }

    libraries_to_run = ["specified", "misspecified"] if run_misspecified else ["specified"]

    try:
        kf_id = SquareRootKalmanFilterSmoother()
        lib_id = ComponentLibrary(
            components=(
                MaternComponent(regularity=2, init_chol=True),
                MaternComponent(regularity=0, init_chol=True),
            ),
            dt=dt,
            component_type="matern",
        )
        dec_id = Decoder(kf=kf_id, library=lib_id, H=H_id, h=None, R=R_id)
        mdl_id = InferenceModel(rng_seed=seed, decoder=dec_id, rank=8)

        param_samples_id, losses_id = mdl_id.train(
            observations=y_train_id[jnp.newaxis, :, :],
            x0=x0_id[jnp.newaxis, ...],
            P0=P0_id[jnp.newaxis, ...] * 1e-15,
            iterations=SVI_ITERATIONS,
        )
        loss_arr = np.asarray(losses_id, dtype=np.float64)
        if not np.all(np.isfinite(loss_arr)):
            raise ValueError("nonfinite SVI loss")

        result_id = mdl_id.infer(
            observations=jnp.array(y_meas_id[None, :, :], dtype=jnp.float64),
            posterior_params=param_samples_id,
            x0=x0_id[jnp.newaxis, ...],
            P0=P0_id[jnp.newaxis, ...] * 1e-15,
            smooth=True,
        )
        result_id_4 = PredictionResult(
            mean=np.array(result_id.mean)[..., :4],
            samples=np.array(result_id.samples)[..., :4],
            cov=np.array(result_id.cov)[..., :4, :4],
        )

        m = metrics(result_id_4, truth_id)
        nrmse_per_dim = m["nrmse_per_dim"]
        mean_s = np.array(result_id_4.mean.squeeze(), dtype=np.float64)
        infer_seconds = perf_counter() - started

        rows: list[dict[str, Any]] = []
        for lib_mode in libraries_to_run:
            map_start = perf_counter()
            mapper_id = _make_mapper(MappingModel)
            if lib_mode == "specified":
                mapper_result = mapper_id.fit_partitioned(
                    result_id_4,
                    phi_fn=dupont_phi_fn,
                    mu0=jnp.array([0.0], dtype=jnp.float64),
                    phi_names=["dupont_friction_basis"],
                )[0]
                mu_in_lib = True
                mu_est = float(np.asarray(mapper_result.known_mu).reshape(-1)[0])
                mu_var = float(mapper_result.joint_coef_cov[0, 0])
                mu_cond_sd = float(np.sqrt(max(mu_var, 0.0)))
                eta_pred, _ = mapper_result.predict(mean_s)
                eta_total_recon = (
                    mu_est * np.asarray(dupont_phi_fn(jnp.asarray(mean_s))).reshape(-1)
                    + np.asarray(eta_pred).reshape(-1)
                )
            else:
                # Misspecified library: true Coulomb sign term removed
                mapper_result = mapper_id.fit(result_id_4)[0]
                mu_in_lib = False
                mu_est = 0.0
                mu_cond_sd = math.nan
                eta_pred, _ = mapper_result.predict(mean_s)
                eta_total_recon = np.asarray(eta_pred).reshape(-1)

            support = list(mapper_result.active_names)
            if "q" in support:
                k = support.index("q")
                B_est = float(mapper_result.active_weights[k])
                B_var = float(mapper_result.active_variances[k])
                B_cond_sd = float(np.sqrt(max(B_var, 0.0)))
            else:
                B_est = 0.0
                B_cond_sd = math.nan

            eta_total_recon_nrmse = float(
                np.sqrt(np.mean((eta_total_recon - eta_total_true) ** 2)) / eta_total_std
            )

            rows.append(
                dict(
                    base_row,
                    library=lib_mode,
                    status="ok",
                    latent_nrmse=float(m["nrmse_state"]),
                    nrmse_q=float(nrmse_per_dim[0]),
                    nrmse_qdot=float(nrmse_per_dim[1]),
                    nrmse_qddot=float(nrmse_per_dim[2]),
                    nrmse_eta=float(nrmse_per_dim[3]),
                    mu_in_library=mu_in_lib,
                    mu_est=mu_est,
                    mu_abs_err=abs(mu_est - MU_TRUE),
                    mu_rel_err=abs(mu_est - MU_TRUE) / MU_TRUE,
                    mu_cond_sd=mu_cond_sd,
                    B_est=B_est,
                    B_abs_err=abs(B_est - B_TRUE),
                    B_rel_err=abs(B_est - B_TRUE) / B_TRUE,
                    B_cond_sd=B_cond_sd,
                    eta_total_recon_nrmse=eta_total_recon_nrmse,
                    support="|".join(support),
                    loss_final=float(loss_arr[-1]),
                    seconds=infer_seconds + (perf_counter() - map_start),
                    error="",
                )
            )
        return rows
    except Exception as exc:
        elapsed = perf_counter() - started
        return [
            dict(
                base_row,
                library=lib_mode,
                status="runtime_failure",
                latent_nrmse=math.nan,
                nrmse_q=math.nan,
                nrmse_qdot=math.nan,
                nrmse_qddot=math.nan,
                nrmse_eta=math.nan,
                mu_in_library=(lib_mode == "specified"),
                mu_est=math.nan,
                mu_abs_err=math.nan,
                mu_rel_err=math.nan,
                mu_cond_sd=math.nan,
                B_est=math.nan,
                B_abs_err=math.nan,
                B_rel_err=math.nan,
                B_cond_sd=math.nan,
                eta_total_recon_nrmse=math.nan,
                support="",
                loss_final=math.nan,
                seconds=elapsed,
                error=repr(exc),
            )
            for lib_mode in libraries_to_run
        ]


def _worker_task(args_tuple: tuple[str, str, float, int, int, bool]) -> list[dict[str, Any]]:
    repo_str, config_id, noise_mult, keep_every, seed, run_misspecified = args_tuple
    rows = run_single_config_seed(
        Path(repo_str), config_id, noise_mult, keep_every, seed, run_misspecified
    )
    for r in rows:
        print(
            f"FINISHED {r['config_id']} ({r['library']}) seed={r['seed']} "
            f"status={r['status']} latent_nrmse={r['latent_nrmse']:.4f} "
            f"mu_err={r['mu_abs_err']:.4f} B_err={r['B_abs_err']:.4f} "
            f"time={r['seconds']:.1f}s",
            flush=True,
        )
    return rows


def _mean_sd(values: list[float]) -> tuple[float, float]:
    import numpy as np

    arr = np.array([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return math.nan, math.nan
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, sd


def aggregate_summary(replicates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import numpy as np

    by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in replicates:
        key = (str(row["config_id"]), str(row["library"]))
        by_key.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for spec in SWEEP_SPECS:
        rows = by_key.get((spec["config_id"], spec["library"]), [])
        ok_rows = [r for r in rows if r["status"] == "ok"]
        n_seeds = len(rows)
        n_ok = len(ok_rows)

        latent_m, latent_s = _mean_sd([float(r["latent_nrmse"]) for r in ok_rows])
        q_m, _ = _mean_sd([float(r["nrmse_q"]) for r in ok_rows])
        qdot_m, _ = _mean_sd([float(r["nrmse_qdot"]) for r in ok_rows])
        qddot_m, _ = _mean_sd([float(r["nrmse_qddot"]) for r in ok_rows])
        eta_m, _ = _mean_sd([float(r["nrmse_eta"]) for r in ok_rows])

        mu_m, mu_s = _mean_sd([float(r["mu_est"]) for r in ok_rows])
        mu_ae_m, mu_ae_s = _mean_sd([float(r["mu_abs_err"]) for r in ok_rows])
        mu_re_m, mu_re_s = _mean_sd([float(r["mu_rel_err"]) for r in ok_rows])

        B_m, B_s = _mean_sd([float(r["B_est"]) for r in ok_rows])
        B_ae_m, B_ae_s = _mean_sd([float(r["B_abs_err"]) for r in ok_rows])
        B_re_m, B_re_s = _mean_sd([float(r["B_rel_err"]) for r in ok_rows])

        recon_m, recon_s = _mean_sd([float(r["eta_total_recon_nrmse"]) for r in ok_rows])
        support_rate_B = (
            float(np.mean(["q" in str(r["support"]).split("|") for r in ok_rows]))
            if n_ok > 0
            else math.nan
        )
        med_sec = (
            float(np.median([float(r["seconds"]) for r in ok_rows]))
            if n_ok > 0
            else math.nan
        )

        summary_rows.append(
            {
                "sweep": spec["sweep"],
                "condition": spec["condition"],
                "noise_mult": spec["noise_mult"],
                "keep_every": spec["keep_every"],
                "library": spec["library"],
                "n_seeds": n_seeds,
                "n_ok": n_ok,
                "latent_nrmse_mean": latent_m,
                "latent_nrmse_sd": latent_s,
                "nrmse_q_mean": q_m,
                "nrmse_qdot_mean": qdot_m,
                "nrmse_qddot_mean": qddot_m,
                "nrmse_eta_mean": eta_m,
                "mu_in_library": spec["library"] == "specified",
                "mu_est_mean": mu_m,
                "mu_est_sd": mu_s,
                "mu_abs_err_mean": mu_ae_m,
                "mu_abs_err_sd": mu_ae_s,
                "mu_rel_err_mean": mu_re_m,
                "mu_rel_err_sd": mu_re_s,
                "B_est_mean": B_m,
                "B_est_sd": B_s,
                "B_abs_err_mean": B_ae_m,
                "B_abs_err_sd": B_ae_s,
                "B_rel_err_mean": B_re_m,
                "B_rel_err_sd": B_re_s,
                "support_rate_B": support_rate_B,
                "eta_total_recon_nrmse_mean": recon_m,
                "eta_total_recon_nrmse_sd": recon_s,
                "median_wall_seconds": med_sec,
            }
        )
    return summary_rows


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO, help="Path to CoDyna-reproducibility.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="List of integer seeds.")
    parser.add_argument("--workers", type=int, default=5, help="Parallel worker processes.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=None,
        help="Optional subset of config_ids to run.",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Re-aggregate summary.csv from existing replicates.csv without running fits.",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    replicates_path = out_dir / "replicates.csv"
    summary_path = out_dir / "summary.csv"

    if args.summary_only:
        with replicates_path.open("r", newline="", encoding="utf-8") as fh:
            replicates = list(csv.DictReader(fh))
        summary_rows = aggregate_summary(replicates)
        write_csv(summary_path, SUMMARY_COLUMNS, summary_rows)
        print(f"Wrote {summary_path} ({len(summary_rows)} rows)")
        return 0

    selected_configs = (
        [c for c in INFERENCE_CONFIGS if c["config_id"] in set(args.configs)]
        if args.configs
        else INFERENCE_CONFIGS
    )

    tasks: list[tuple[str, str, float, int, int, bool]] = []
    for cfg in selected_configs:
        run_misspec = cfg["config_id"] == "baseline_1x_stride1"
        for seed in args.seeds:
            tasks.append(
                (
                    str(repo),
                    cfg["config_id"],
                    float(cfg["noise_mult"]),
                    int(cfg["keep_every"]),
                    int(seed),
                    run_misspec,
                )
            )

    print(
        f"Running {len(tasks)} Coulomb inference fits across {len(selected_configs)} configs "
        f"x {len(args.seeds)} seeds with {args.workers} workers...",
        flush=True,
    )

    all_rows: list[dict[str, Any]] = []
    if args.workers <= 1:
        for task in tasks:
            all_rows.extend(_worker_task(task))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker_task, task) for task in tasks]
            for fut in as_completed(futures):
                all_rows.extend(fut.result())

    config_order = {c["config_id"]: i for i, c in enumerate(INFERENCE_CONFIGS)}
    lib_order = {"specified": 0, "misspecified": 1}
    all_rows.sort(
        key=lambda r: (
            config_order.get(str(r["config_id"]), 999),
            lib_order.get(str(r["library"]), 99),
            int(r["seed"]),
        )
    )

    write_csv(replicates_path, REPLICATE_COLUMNS, all_rows)
    summary_rows = aggregate_summary(all_rows)
    write_csv(summary_path, SUMMARY_COLUMNS, summary_rows)

    print(f"\nWrote {replicates_path} ({len(all_rows)} rows)")
    print(f"Wrote {summary_path} ({len(summary_rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
