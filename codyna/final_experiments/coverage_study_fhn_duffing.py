#!/usr/bin/env python3
"""Coverage study for FitzHugh-Nagumo (FHN) and Duffing SDOF CoDyna pipelines.

Case pipelines present under
codyna/final_experiments/prognosis_comparison/case_pipelines/:
  - allen_cahn_known_eps2_sparse.py
  - allen_cahn_unknown_eps2_sparse.py
  - burgers_dense.py
  - burgers_sparse.py
  - dupont_known_mu.py
  - dupont_unknown_mu.py
  - fitzhugh_nagumo.py

Notes on pipeline sources:
  - FHN compiles the exact load/fit sections of
    codyna/final_experiments/prognosis_comparison/case_pipelines/fitzhugh_nagumo.py
    (via `codyna/final_experiments/fresh_noise_coefficients.py) on fitzhugh_nagumo_data_updated.csv,
    injecting fresh independent Gaussian observation noise on id_v at the dataset's
    native noise level: 0.01 * rms(id_v).
  - No separate Duffing pipeline exists under case_pipelines/; therefore Duffing
    uses the repository's Duffing SDOF simulator
    (codyna/experiments/datasets/simulation/duffing_sdof.py: m*q'' + c*q' + k*q + alpha*q^3 = f(t),
    m=1.0, c=0.2, k=100.0, alpha=1000.0, native acceleration noise 0.05 * std(x_id_full[:, 2]))
    with the codyna library directly (SquareRootKalmanFilterSmoother, ComponentLibrary,
    Decoder, InferenceModel, MappingModel) following Appendix E / SDOF conventions.

Runs N independent observation-noise draws (seeds 0..N-1) with fixed fit_seed=0 and
at most 3 parallel worker processes, saving:
  - results/coverage_fhn_duffing/fhn_draws.csv
  - results/coverage_fhn_duffing/duffing_draws.csv
  - results/coverage_fhn_duffing/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import os
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "coverage_fhn_duffing"

CASE_PIPELINES_LIST = (
    "allen_cahn_known_eps2_sparse.py",
    "allen_cahn_unknown_eps2_sparse.py",
    "burgers_dense.py",
    "burgers_sparse.py",
    "dupont_known_mu.py",
    "dupont_unknown_mu.py",
    "fitzhugh_nagumo.py",
)

DRAW_COLUMNS = (
    "case",
    "seed",
    "fit_seed",
    "generator_sd",
    "record_sd",
    "coefficient",
    "truth",
    "mean",
    "posterior_sd",
    "lower_2sd",
    "upper_2sd",
    "within_2sd",
    "z_score",
    "status",
    "support",
    "loss_final",
    "seconds",
    "error",
)

SUMMARY_COLUMNS = (
    "case",
    "coefficient",
    "truth",
    "n_draws",
    "n_ok",
    "mean_of_means",
    "bias",
    "empirical_sd",
    "mean_posterior_sd",
    "median_posterior_sd",
    "empirical_sd_over_reported_sd",
    "within_2sd_count",
    "within_2sd_rate",
)

CASE_COEFFICIENTS: dict[str, tuple[tuple[str, float, tuple[str, ...]], ...]] = {
    "fhn": (("cubic", 1.0 / 3.0, ("q^3", "x0^3")),),
    "duffing": (("alpha", 1000.0, ("q^3", "x0^3")),),
}


def _configure_worker_env(plot_dir: str) -> None:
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
    os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = plot_dir


def _extract_coeff_rows(
    case: str,
    common: dict[str, Any],
    mapper: Any,
) -> list[dict[str, Any]]:
    support = list(mapper.active_names)
    rows: list[dict[str, Any]] = []
    for coeff, truth, candidate_names in CASE_COEFFICIENTS[case]:
        row = dict(
            common,
            coefficient=coeff,
            truth=truth,
            within_2sd=False,
            status="missing_support",
        )
        matched_idx = None
        for cname in candidate_names:
            if cname in support:
                matched_idx = support.index(cname)
                break
        if matched_idx is None:
            rows.append(row)
            continue

        mean = float(mapper.active_weights[matched_idx])
        variance = float(mapper.active_variances[matched_idx])
        if not np.isfinite(mean) or not np.isfinite(variance) or variance < 0.0:
            rows.append(dict(row, status="invalid_posterior"))
            continue

        sd = float(np.sqrt(variance))
        lo = mean - 2.0 * sd
        hi = mean + 2.0 * sd
        within = abs(mean - truth) <= 2.0 * sd
        z_score = (mean - truth) / sd if sd > 0.0 else math.nan
        rows.append(
            dict(
                row,
                status="ok",
                mean=mean,
                posterior_sd=sd,
                lower_2sd=lo,
                upper_2sd=hi,
                within_2sd=within,
                z_score=z_score,
            )
        )
    return rows


def _run_fhn_draw(task: tuple[str, int, int, str]) -> list[dict[str, Any]]:
    """Run a single independent noise draw for FitzHugh-Nagumo."""
    repo_str, noise_seed, fit_seed, plot_dir = task
    _configure_worker_env(plot_dir)

    repo = Path(repo_str).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    exp_dir = str(Path(__file__).resolve().parent)
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

    from fresh_noise_coefficients import (
        PIPELINE_REL,
        compile_case_sections,
        enable_jax_x64,
    )

    enable_jax_x64()
    source, load_case, fit_case = compile_case_sections(repo, "fhn")
    assert source == repo / PIPELINE_REL / "fitzhugh_nagumo.py"

    started = perf_counter()
    random.seed(fit_seed)
    np.random.seed(fit_seed)
    ns: dict[str, Any] = {
        "os": os,
        "sys": sys,
        "Path": Path,
        "seed": fit_seed,
        "__file__": str(source),
        "__name__": "__coverage_study_fhn__",
    }
    common: dict[str, Any] = {
        "case": "fhn",
        "seed": noise_seed,
        "fit_seed": fit_seed,
        "error": "",
    }

    prev_cwd = Path.cwd()
    os.chdir(repo)
    rows: list[dict[str, Any]] = []
    try:
        exec(load_case, ns)
        clean_v = np.asarray(ns["id_v"], dtype=np.float64)
        generator_sd = float(0.01 * np.sqrt(np.mean(clean_v**2)))
        noise = np.random.default_rng(noise_seed).normal(0.0, generator_sd, clean_v.size)
        ns["id_v_meas"] = clean_v + noise
        record_sd = float(np.std(noise))
        common["generator_sd"] = generator_sd
        common["record_sd"] = record_sd

        exec(fit_case, ns)

        mapper = ns["mapper_results"][0]
        support = list(mapper.active_names)
        losses = np.asarray(ns["losses_id"], dtype=float)
        if not np.all(np.isfinite(losses)):
            raise ValueError("nonfinite SVI loss")

        common["support"] = "|".join(support)
        common["loss_final"] = float(losses[-1])
        common["seconds"] = perf_counter() - started
        rows = _extract_coeff_rows("fhn", common, mapper)
    except Exception as exc:
        elapsed = perf_counter() - started
        rows = [
            dict(
                common,
                coefficient=coeff,
                truth=truth,
                within_2sd=False,
                status="runtime_failure",
                seconds=elapsed,
                error=repr(exc),
            )
            for coeff, truth, _ in CASE_COEFFICIENTS["fhn"]
        ]
    finally:
        os.chdir(prev_cwd)
        try:
            import jax

            jax.clear_caches()
        except Exception:
            pass

    print(
        f"[fhn seed={noise_seed:02d}] done in {perf_counter() - started:.1f}s | "
        + " | ".join(
            f"{r['coefficient']}={r.get('mean', math.nan):.6f} +/- {r.get('posterior_sd', math.nan):.6f} "
            f"(2sd:{r['within_2sd']}, support={r.get('support', '')})"
            for r in rows
        ),
        flush=True,
    )
    return rows


def _run_duffing_draw(task: tuple[str, int, int, str]) -> list[dict[str, Any]]:
    """Run a single independent noise draw for the Duffing SDOF oscillator."""
    repo_str, noise_seed, fit_seed, plot_dir = task
    _configure_worker_env(plot_dir)

    repo = Path(repo_str).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import jax

    jax.config.update("jax_enable_x64", True)
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Failed to enable JAX x64 mode.")

    import jax.numpy as jnp

    from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
    from codyna.experiments.datasets.simulation import duffing_sdof as ds
    from codyna.library.builder import ComponentLibrary
    from codyna.model.decoder import Decoder
    from codyna.model.inferrer import InferenceModel
    from codyna.model.mapper import MappingModel

    started = perf_counter()
    random.seed(fit_seed)
    np.random.seed(fit_seed)

    common: dict[str, Any] = {
        "case": "duffing",
        "seed": noise_seed,
        "fit_seed": fit_seed,
        "error": "",
    }

    prev_cwd = Path.cwd()
    os.chdir(repo)
    rows: list[dict[str, Any]] = []
    try:
        dt = float(ds.dt)
        mass = float(ds.mass)
        damping = float(ds.damping)
        stiffness = float(ds.stiffness)
        x_id = np.asarray(ds.x_id, dtype=np.float64)
        eta_id = np.asarray(ds.eta_id, dtype=np.float64)
        f_id = np.asarray(ds.f_id, dtype=np.float64)
        n_steps = len(x_id)
        train_idx = int(0.8 * n_steps)

        clean_a = x_id[:, 2]
        generator_sd = float(ds.accel_noise_std)
        noise = np.random.default_rng(noise_seed).normal(0.0, generator_sd, clean_a.size)
        accel_meas = clean_a + noise
        record_sd = float(np.std(noise))
        common["generator_sd"] = generator_sd
        common["record_sd"] = record_sd

        y_meas_id = np.column_stack([accel_meas, f_id]).astype(np.float64)
        y_train_id = jnp.array(y_meas_id[:train_idx], dtype=jnp.float64)

        H_id = jnp.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [stiffness, damping, mass, 1.0],
            ],
            dtype=jnp.float64,
        )
        R_id = jnp.diag(
            jnp.array([float(record_sd**2), 1e-8], dtype=jnp.float64)
        )

        x0_id = jnp.array(
            [x_id[0, 0], x_id[0, 1], x_id[0, 2], eta_id[0]], dtype=jnp.float64
        ).reshape(4, 1)
        P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-10

        kf_id = SquareRootKalmanFilterSmoother()
        lib_id = ComponentLibrary.from_regularities(
            regularities=[2, 0], dt=dt, component_type="matern"
        )
        dec_id = Decoder(kf=kf_id, library=lib_id, H=H_id, R=R_id)
        mdl_id = InferenceModel(rng_seed=fit_seed, decoder=dec_id, rank=8)

        param_samples_id, losses_id = mdl_id.train(
            observations=y_train_id[jnp.newaxis, :, :],
            x0=x0_id[jnp.newaxis, ...],
            P0=P0_id[jnp.newaxis, ...],
            iterations=1000,
            learning_rate=1e-2,
            clip_norm=10.0,
            posterior_samples=120,
        )

        losses = np.asarray(losses_id, dtype=float)
        if not np.all(np.isfinite(losses)):
            raise ValueError("nonfinite SVI loss")

        result_id = mdl_id.infer(
            observations=jnp.array(y_meas_id, dtype=jnp.float64)[jnp.newaxis, :, :],
            posterior_params=param_samples_id,
            x0=x0_id[jnp.newaxis, ...],
            P0=P0_id[jnp.newaxis, ...],
            smooth=True,
        )

        mapper_model = MappingModel(
            state_indices=[0, 1],
            eta_index=3,
            degree=3,
            min_degree=2,
            use_kernel_basis=False,
            k_target=1,
            epochs=4000,
            warmup_epochs=800,
            lr_lam=5e-3,
            lam_init=5e-2,
            dual_update_every=25,
            eval_threshold=0.49,
            show_progress=False,
            seed=42,
        )
        mapper_results = mapper_model.fit(result_id, per_partition=False)
        mapper = mapper_results[0]
        support = list(mapper.active_names)

        common["support"] = "|".join(support)
        common["loss_final"] = float(losses[-1])
        common["seconds"] = perf_counter() - started
        rows = _extract_coeff_rows("duffing", common, mapper)
    except Exception as exc:
        elapsed = perf_counter() - started
        rows = [
            dict(
                common,
                coefficient=coeff,
                truth=truth,
                within_2sd=False,
                status="runtime_failure",
                seconds=elapsed,
                error=repr(exc),
            )
            for coeff, truth, _ in CASE_COEFFICIENTS["duffing"]
        ]
    finally:
        os.chdir(prev_cwd)
        try:
            import jax

            jax.clear_caches()
        except Exception:
            pass

    print(
        f"[duffing seed={noise_seed:02d}] done in {perf_counter() - started:.1f}s | "
        + " | ".join(
            f"{r['coefficient']}={r.get('mean', math.nan):.4f} +/- {r.get('posterior_sd', math.nan):.4f} "
            f"(2sd:{r['within_2sd']}, support={r.get('support', '')})"
            for r in rows
        ),
        flush=True,
    )
    return rows


def summarize_case(case: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for coeff, truth, _ in CASE_COEFFICIENTS[case]:
        c_rows = [r for r in rows if r["coefficient"] == coeff]
        ok_rows = [r for r in c_rows if r["status"] == "ok"]
        n_draws = len(c_rows)
        n_ok = len(ok_rows)
        means = np.array([float(r["mean"]) for r in ok_rows], dtype=float)
        sds = np.array([float(r["posterior_sd"]) for r in ok_rows], dtype=float)
        within_count = sum(
            1
            for r in c_rows
            if str(r["within_2sd"]).lower() in ("true", "1")
        )
        mean_of_means = float(np.mean(means)) if n_ok else math.nan
        bias = mean_of_means - truth if n_ok else math.nan
        empirical_sd = float(np.std(means, ddof=1)) if n_ok > 1 else math.nan
        mean_post_sd = float(np.mean(sds)) if n_ok else math.nan
        median_post_sd = float(np.median(sds)) if n_ok else math.nan
        ratio = (
            empirical_sd / mean_post_sd
            if (np.isfinite(empirical_sd) and np.isfinite(mean_post_sd) and mean_post_sd > 0.0)
            else math.nan
        )
        summaries.append(
            {
                "case": case,
                "coefficient": coeff,
                "truth": truth,
                "n_draws": n_draws,
                "n_ok": n_ok,
                "mean_of_means": mean_of_means,
                "bias": bias,
                "empirical_sd": empirical_sd,
                "mean_posterior_sd": mean_post_sd,
                "median_posterior_sd": median_post_sd,
                "empirical_sd_over_reported_sd": ratio,
                "within_2sd_count": within_count,
                "within_2sd_rate": within_count / n_draws if n_draws else math.nan,
            }
        )
    return summaries


def write_summary(out_dir: Path) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for case in ("fhn", "duffing"):
        draws_csv = out_dir / f"{case}_draws.csv"
        if not draws_csv.exists():
            continue
        with draws_csv.open("r", newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        summary_rows.extend(summarize_case(case, rows))

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)
    return summary_rows


def run_case(
    case: str,
    repo: Path,
    out_dir: Path,
    n_draws: int,
    fit_seed: int,
    workers: int,
) -> list[dict[str, Any]]:
    runner = _run_fhn_draw if case == "fhn" else _run_duffing_draw
    draws_csv = out_dir / f"{case}_draws.csv"
    all_rows: list[dict[str, Any]] = []
    started_all = perf_counter()

    with tempfile.TemporaryDirectory(prefix=f"codyna_cov_{case}_plots_") as plot_dir:
        tasks = [
            (str(repo), seed, fit_seed, plot_dir)
            for seed in range(n_draws)
        ]
        n_workers = max(1, min(workers, 3, n_draws))
        print(
            f"Starting {case.upper()} coverage study: N={n_draws} draws "
            f"(seeds 0..{n_draws - 1}), workers={n_workers}, fit_seed={fit_seed}",
            flush=True,
        )
        if n_workers == 1:
            for task in tasks:
                all_rows.extend(runner(task))
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=n_workers) as pool:
                for draw_rows in pool.imap_unordered(runner, tasks):
                    all_rows.extend(draw_rows)

    coeff_order = {c: i for i, (c, _, _) in enumerate(CASE_COEFFICIENTS[case])}
    all_rows.sort(key=lambda r: (int(r["seed"]), coeff_order[r["coefficient"]]))

    with draws_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=DRAW_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = write_summary(out_dir)
    print(
        f"\nCompleted {case.upper()} ({n_draws} draws) in {perf_counter() - started_all:.1f}s.",
        flush=True,
    )
    for s in summary_rows:
        if s["case"] == case:
            print(
                f"  {s['case']}/{s['coefficient']}: truth={s['truth']}, ok={s['n_ok']}/{s['n_draws']}, "
                f"mean={s['mean_of_means']:.6f} (bias={s['bias']:+.6f}), "
                f"emp_sd={s['empirical_sd']:.6f}, mean_post_sd={s['mean_posterior_sd']:.6f}, "
                f"emp/rep={s['empirical_sd_over_reported_sd']:.4f}, "
                f"within_2sd={s['within_2sd_count']}/{s['n_draws']} ({100.0 * s['within_2sd_rate']:.1f}%)",
                flush=True,
            )
    print(f"Saved: {draws_csv} and {out_dir / 'summary.csv'}", flush=True)
    return all_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help=f"Path to CoDyna-reproducibility repo (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--case",
        choices=("fhn", "duffing", "both"),
        default="both",
        help="Case(s) to run: fhn, duffing, or both (FHN first, then Duffing).",
    )
    parser.add_argument(
        "--n-draws",
        type=int,
        default=30,
        help="Number of independent noise draws, seeds 0..N-1 (default: 30).",
    )
    parser.add_argument(
        "--fit-seed",
        type=int,
        default=0,
        help="Fixed InferenceModel seed (default: 0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of parallel worker processes, capped at 3 (default: 3).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Rebuild summary.csv from existing *_draws.csv files without running new draws.",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    pipelines_dir = repo / "codyna" / "final_experiments" / "prognosis_comparison" / "case_pipelines"
    found = sorted(p.name for p in pipelines_dir.glob("*.py"))
    print("Repo case_pipelines/*.py:", ", ".join(found), flush=True)

    if args.summary_only:
        summary_rows = write_summary(out_dir)
        for s in summary_rows:
            print(s)
        return 0

    if args.workers > 3:
        print(f"Capping workers from {args.workers} to 3.", flush=True)

    cases = ("fhn", "duffing") if args.case == "both" else (args.case,)
    for case in cases:
        run_case(case, repo, out_dir, args.n_draws, args.fit_seed, min(args.workers, 3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
