#!/usr/bin/env python3
"""Coverage study for the Coulomb (Dupont SDOF unknown-mu) CoDyna pipeline.

Runs N independent observation-noise draws (seeds 0..N-1) on the same clean
Coulomb trajectory using the exact compiled load/fit blocks of
codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py
(InferenceModel, Decoder, SquareRootKalmanFilterSmoother, ComponentLibrary with
MaternComponent, and MappingModel.fit_partitioned), matching
`codyna/final_experiments/coulomb_bias_diagnostic.py and `codyna/final_experiments/fresh_noise_coefficients.py.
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
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "coverage_study"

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

COEFFICIENTS: tuple[tuple[str, float, str | None], ...] = (
    ("mu", 0.5, None),
    ("B", 2.0, "q"),
)


def _run_one_draw(task: tuple[str, int, int, str]) -> list[dict[str, Any]]:
    """Run a single independent noise draw in an isolated process."""
    repo_str, noise_seed, fit_seed, plot_dir = task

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
    source, load_case, fit_case = compile_case_sections(repo, "coulomb")
    assert source == repo / PIPELINE_REL / "dupont_unknown_mu.py"

    started = perf_counter()
    random.seed(fit_seed)
    np.random.seed(fit_seed)
    ns: dict[str, Any] = {
        "os": os,
        "sys": sys,
        "Path": Path,
        "seed": fit_seed,
        "__file__": str(source),
        "__name__": "__coverage_study__",
    }
    common: dict[str, Any] = {
        "case": "coulomb",
        "seed": noise_seed,
        "fit_seed": fit_seed,
        "error": "",
    }

    prev_cwd = Path.cwd()
    os.chdir(repo)
    rows: list[dict[str, Any]] = []
    try:
        exec(load_case, ns)
        clean_qddot = ns["x_true"][:, 2]
        generator_sd = float(0.05 * np.std(clean_qddot))
        noise = np.random.default_rng(noise_seed).normal(
            0.0, generator_sd, clean_qddot.size
        )
        ns["qddot_meas"] = clean_qddot + noise
        record_sd = float(np.std(noise))
        common["generator_sd"] = generator_sd
        common["record_sd"] = record_sd

        exec(fit_case, ns)

        mapper = ns["mapper_results"][0]
        support = list(mapper.active_names)
        losses = np.asarray(ns["losses_id"], dtype=float)
        if not np.all(np.isfinite(losses)):
            raise ValueError("nonfinite SVI loss")

        elapsed = perf_counter() - started
        common["support"] = "|".join(support)
        common["loss_final"] = float(losses[-1])
        common["seconds"] = elapsed

        for coeff, truth, term_name in COEFFICIENTS:
            row = dict(
                common,
                coefficient=coeff,
                truth=truth,
                within_2sd=False,
                status="missing_support",
            )
            if term_name is None:
                mean = float(np.asarray(mapper.known_mu).reshape(-1)[0])
                variance = float(mapper.joint_coef_cov[0, 0])
            elif term_name in support:
                idx = support.index(term_name)
                mean = float(mapper.active_weights[idx])
                variance = float(mapper.active_variances[idx])
            else:
                rows.append(row)
                continue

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
            for coeff, truth, _ in COEFFICIENTS
        ]
    finally:
        os.chdir(prev_cwd)

    print(
        f"[seed={noise_seed:02d}] done in {perf_counter() - started:.1f}s | "
        + " | ".join(
            f"{r['coefficient']}={r.get('mean', math.nan):.5f} +/- {r.get('posterior_sd', math.nan):.5f} (2sd:{r['within_2sd']})"
            for r in rows
        ),
        flush=True,
    )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for coeff, truth, _ in COEFFICIENTS:
        c_rows = [r for r in rows if r["coefficient"] == coeff]
        ok_rows = [r for r in c_rows if r["status"] == "ok"]
        n_draws = len(c_rows)
        n_ok = len(ok_rows)
        means = np.array([float(r["mean"]) for r in ok_rows], dtype=float)
        sds = np.array([float(r["posterior_sd"]) for r in ok_rows], dtype=float)
        within_count = sum(1 for r in c_rows if bool(r["within_2sd"]))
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
                "case": "coulomb",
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help=f"Path to CoDyna-reproducibility repo (default: {DEFAULT_REPO}).",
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
        default=5,
        help="Number of parallel worker processes (default: 5).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    draws_csv = out_dir / "coulomb_draws.csv"
    summary_csv = out_dir / "coulomb_summary.csv"

    all_rows: list[dict[str, Any]] = []
    started_all = perf_counter()

    with tempfile.TemporaryDirectory(prefix="codyna_cov_plots_") as plot_dir:
        tasks = [
            (str(repo), seed, args.fit_seed, plot_dir)
            for seed in range(args.n_draws)
        ]
        workers = max(1, min(args.workers, args.n_draws))
        print(
            f"Starting Coulomb coverage study: N={args.n_draws} draws "
            f"(seeds 0..{args.n_draws - 1}), workers={workers}, fit_seed={args.fit_seed}",
            flush=True,
        )
        if workers == 1:
            for task in tasks:
                all_rows.extend(_run_one_draw(task))
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                for draw_rows in pool.imap_unordered(_run_one_draw, tasks):
                    all_rows.extend(draw_rows)

    coeff_order = {c: i for i, (c, _, _) in enumerate(COEFFICIENTS)}
    all_rows.sort(key=lambda r: (int(r["seed"]), coeff_order[r["coefficient"]]))

    with draws_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=DRAW_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = summarize(all_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nCompleted {args.n_draws} draws in {perf_counter() - started_all:.1f}s.", flush=True)
    for s in summary_rows:
        print(
            f"{s['coefficient']}: truth={s['truth']}, ok={s['n_ok']}/{s['n_draws']}, "
            f"mean={s['mean_of_means']:.6f} (bias={s['bias']:+.6f}), "
            f"emp_sd={s['empirical_sd']:.6f}, mean_post_sd={s['mean_posterior_sd']:.6f}, "
            f"emp/rep={s['empirical_sd_over_reported_sd']:.4f}, "
            f"within_2sd={s['within_2sd_count']}/{s['n_draws']} ({100.0 * s['within_2sd_rate']:.1f}%)",
            flush=True,
        )
    print(f"Saved:\n  {draws_csv}\n  {summary_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
