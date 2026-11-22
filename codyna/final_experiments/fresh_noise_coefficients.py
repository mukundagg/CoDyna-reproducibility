#!/usr/bin/env python3
"""Fresh-noise (or archived-noise) coefficient UQ runner for published CoDyna pipelines."""

from __future__ import annotations

import argparse
import ast
import csv
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

os.environ["JAX_ENABLE_X64"] = "1"
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

Z_95 = 1.959963984540054
PIPELINE_REL = Path("codyna/final_experiments/prognosis_comparison/case_pipelines")
COLUMNS = (
    "case", "draw", "noise_entropy", "fit_seed", "generator_sd", "record_sd",
    "coefficient", "truth", "mean", "conditional_sd", "lower95", "upper95",
    "covered", "status", "support", "seconds", "loss_final", "error",
)
CASES: dict[str, dict[str, Any]] = {
    "coulomb": {"case_index": 0, "filename": "dupont_unknown_mu.py", "noise_var": "qddot_noise_std", "measurement": "qddot_meas", "coefficients": (("mu", 0.5, None), ("B", 2.0, "q"))},
    "fhn": {"case_index": 1, "filename": "fitzhugh_nagumo.py", "noise_var": "noise_std", "measurement": "id_v_meas", "coefficients": (("cubic", 1 / 3, "q^3"),)},
}
FORBIDDEN_NAMES = {"_IN_COLAB", "_HAS_GPU", "google", "plt", "subprocess"}
FORBIDDEN_CALLS = {
    "figure", "plot", "subplots", "show", "savefig", "plot_posterior",
    "plot_mapper_posterior", "plot_timeseries_panel", "plot_phase",
    "_ensure_codyna_runtime_deps", "_has_nvidia_gpu", "run",
}


def enable_jax_x64() -> None:
    os.environ["JAX_ENABLE_X64"] = "1"
    import jax

    jax.config.update("jax_enable_x64", True)
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("Failed to enable JAX x64 mode.")


def resolve_repo(repo_arg: Path | None) -> Path:
    candidates = [p.expanduser() for p in (repo_arg, Path(os.environ["CODYNA_REPO"]) if "CODYNA_REPO" in os.environ else None) if p is not None]
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / PIPELINE_REL).is_dir():
            return resolved
    raise FileNotFoundError(f"CoDyna repo not found (pass --repo or set CODYNA_REPO; checked {repo_arg!r}).")


def _assigns(node: ast.stmt, target_name: str) -> bool:
    return isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == target_name for t in node.targets)


def _verify_no_colab_or_plotting(nodes: list[ast.stmt]) -> None:
    for stmt in nodes:
        if isinstance(stmt, ast.FunctionDef):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name) and sub.id in FORBIDDEN_NAMES:
                raise RuntimeError(f"Forbidden symbol {sub.id!r} at line {sub.lineno}")
            if isinstance(sub, ast.Call):
                fn = sub.func
                name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
                if name in FORBIDDEN_CALLS:
                    raise RuntimeError(f"Forbidden call {name!r} at line {sub.lineno}")


def compile_case_sections(repo: Path, case: str) -> tuple[Path, Any, Any]:
    spec = CASES[case]
    source = repo / PIPELINE_REL / spec["filename"]
    body = ast.parse(source.read_text(encoding="utf-8")).body
    start_idx = next((i for i, n in enumerate(body) if isinstance(n, ast.FunctionDef) and n.name == "_find_repo_root"), None)
    if start_idx is None:
        raise ValueError(f"Missing _find_repo_root anchor in {source}")
    noise_idx = next((i for i in range(start_idx, len(body)) if _assigns(body[i], spec["noise_var"])), None)
    if noise_idx is None:
        raise ValueError(f"Missing {spec['noise_var']} anchor in {source}")
    end_idx = next((i for i in range(noise_idx, len(body)) if _assigns(body[i], "mapper_results")), None)
    if end_idx is None:
        raise ValueError(f"Missing mapper_results anchor in {source}")
    load_nodes = [n for n in body[start_idx:noise_idx] if not isinstance(n, ast.Expr)]
    fit_nodes = [n for n in body[noise_idx : end_idx + 1] if not isinstance(n, ast.Expr)]
    _verify_no_colab_or_plotting(load_nodes + fit_nodes)
    return (
        source,
        compile(ast.Module(body=load_nodes, type_ignores=[]), str(source), "exec"),
        compile(ast.Module(body=fit_nodes, type_ignores=[]), str(source), "exec"),
    )


def run_cohort(
    repo: Path, case: str, start: int, draws: int, out: Path, fit_seed: int = 0, archived_noise: bool = False
) -> Path:
    enable_jax_x64()
    spec, is_coulomb = CASES[case], case == "coulomb"
    out_path = out.resolve()
    source, load_case, fit_case = compile_case_sections(repo, case)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prev_cwd = Path.cwd()
    os.chdir(repo)
    try:
        with out_path.open("x", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            fh.flush()
            for draw in range(start, start + draws):
                started = perf_counter()
                random.seed(fit_seed)
                np.random.seed(fit_seed)
                ns: dict[str, Any] = {"os": os, "sys": sys, "Path": Path, "seed": fit_seed, "__file__": str(source), "__name__": "__cohort__"}
                entropy = (20261122, spec["case_index"], draw)
                common: dict[str, Any] = dict(
                    case=case, draw=draw,
                    noise_entropy="archived" if archived_noise else ":".join(map(str, entropy)),
                    fit_seed=fit_seed,
                )
                rows = []
                try:
                    exec(load_case, ns)
                    clean = ns["x_true"][:, 2] if is_coulomb else ns["id_v"]
                    scale = 0.05 * np.std(clean) if is_coulomb else 0.01 * np.sqrt(np.mean(clean**2))
                    meas_key = spec["measurement"]
                    if archived_noise:
                        record_sd = np.std(ns[meas_key] - clean)
                    else:
                        noise = np.random.default_rng(np.random.SeedSequence(entropy)).normal(0, scale, clean.size)
                        ns[meas_key] = clean + noise
                        record_sd = np.std(noise)
                    common.update(generator_sd=scale, record_sd=record_sd)
                    exec(fit_case, ns)
                    mapper = ns["mapper_results"][0]
                    support = list(mapper.active_names)
                    loss = np.asarray(ns["losses_id"], dtype=float)
                    if not np.all(np.isfinite(loss)):
                        raise ValueError("nonfinite SVI loss")
                    common.update(support="|".join(support), seconds=perf_counter() - started, loss_final=loss[-1])
                    for coefficient, truth, name in spec["coefficients"]:
                        row = dict(common, coefficient=coefficient, truth=truth, covered=False, status="missing_support")
                        if name is None:
                            mean, variance = float(np.asarray(mapper.known_mu).reshape(-1)[0]), float(mapper.joint_coef_cov[0, 0])
                        elif name in support:
                            k = support.index(name)
                            mean, variance = float(mapper.active_weights[k]), float(mapper.active_variances[k])
                        else:
                            rows.append(row)
                            continue
                        if not np.isfinite(mean) or not np.isfinite(variance) or variance < 0:
                            rows.append(dict(row, status="invalid_posterior"))
                            continue
                        sd = float(np.sqrt(variance))
                        lo, hi = mean - Z_95 * sd, mean + Z_95 * sd
                        rows.append(dict(row, status="ok", mean=mean, conditional_sd=sd, lower95=lo, upper95=hi, covered=lo <= truth <= hi))
                except Exception as error:
                    rows = [dict(
                        common, coefficient=coefficient, truth=truth, covered=False,
                        status="runtime_failure", seconds=perf_counter() - started, error=repr(error),
                    ) for coefficient, truth, _ in spec["coefficients"]]
                writer.writerows(rows)
                fh.flush()
                print("FINISHED", case, draw, perf_counter() - started, flush=True)
    finally:
        os.chdir(prev_cwd)
    return out_path


def wilson_interval(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    if n <= 0:
        return math.nan, math.nan
    p, z2 = k / n, z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def aggregate_shards(paths: Sequence[Path]) -> list[dict[str, Any]]:
    seen: set[tuple[str, int, str]] = set()
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for path in paths:
        with Path(path).open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = (row["case"], int(row["draw"]), row["coefficient"])
                if key in seen:
                    raise ValueError(f"Overlapping shard entry for {key} in {path}")
                seen.add(key)
                groups[(row["case"], row["coefficient"])].append(row)
    summaries: list[dict[str, Any]] = []
    for (case, coeff), rows in groups.items():
        n_total = len(rows)
        statuses = Counter(row["status"] for row in rows)
        ok_rows = [r for r in rows if r["status"] == "ok"]
        n_ok = len(ok_rows)
        cov_e2e = sum(1 for r in rows if r["covered"].lower() in ("true", "1"))
        cov_cond = sum(1 for r in ok_rows if r["covered"].lower() in ("true", "1"))
        e2e_lo, e2e_hi = wilson_interval(cov_e2e, n_total)
        cond_lo, cond_hi = wilson_interval(cov_cond, n_ok)
        means = np.array([float(r["mean"]) for r in ok_rows], dtype=float)
        cond_sds = np.array([float(r["conditional_sd"]) for r in ok_rows], dtype=float)
        summaries.append({
            "case": case, "coefficient": coeff, "truth": float(rows[0]["truth"]),
            "n_total": n_total, "n_ok": n_ok, "statuses": dict(statuses),
            "covered_e2e": cov_e2e, "rate_e2e": cov_e2e / n_total, "wilson_e2e_lo": e2e_lo, "wilson_e2e_hi": e2e_hi,
            "covered_cond": cov_cond, "rate_cond": cov_cond / n_ok if n_ok else math.nan, "wilson_cond_lo": cond_lo, "wilson_cond_hi": cond_hi,
            "mean_est": float(np.mean(means)) if n_ok else math.nan,
            "mean_bias": float(np.mean(means)) - float(rows[0]["truth"]) if n_ok else math.nan,
            "sample_sd": float(np.std(means, ddof=1)) if n_ok > 1 else math.nan,
            "mean_conditional_sd": float(np.mean(cond_sds)) if n_ok else math.nan,
            "mean_interval_width": 2 * Z_95 * float(np.mean(cond_sds)) if n_ok else math.nan,
        })
    return summaries


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fresh-noise coefficient UQ runner and shard aggregator.")
    p.add_argument("--repo", type=Path, default=None, help="CoDyna repository root (or set CODYNA_REPO).")
    p.add_argument("--case", choices=tuple(CASES), help="Case to run: coulomb or fhn.")
    p.add_argument("--start", type=int, default=0, help="Starting draw index (default: 0).")
    p.add_argument("--draws", type=int, default=30, help="Number of draws to run (default: 30).")
    p.add_argument("--out", type=Path, default=None, help="Output CSV path (created exclusively).")
    p.add_argument("--fit-seed", type=int, default=0, help="Fixed InferenceModel seed (default: 0).")
    p.add_argument("--archived-noise", action="store_true", help="Use archived CSV noise instead of fresh draws.")
    p.add_argument("--summary-only", nargs="+", type=Path, metavar="CSV", help="Aggregate non-overlapping shard CSVs.")
    args = p.parse_args(argv)
    if args.summary_only:
        for s in aggregate_shards(args.summary_only):
            print(
                f"{s['case']}/{s['coefficient']} (truth={s['truth']:.6g}): ok={s['n_ok']}/{s['n_total']} | "
                f"e2e={s['covered_e2e']}/{s['n_total']} ({s['rate_e2e']:.3f}, Wilson95 [{s['wilson_e2e_lo']:.3f}, {s['wilson_e2e_hi']:.3f}]) | "
                f"cond={s['covered_cond']}/{s['n_ok']} ({s['rate_cond']:.3f}, Wilson95 [{s['wilson_cond_lo']:.3f}, {s['wilson_cond_hi']:.3f}]) | "
                f"mean={s['mean_est']:.6f}, bias={s['mean_bias']:+.6f}, sample_sd={s['sample_sd']:.6f}, "
                f"mean_cond_sd={s['mean_conditional_sd']:.6f}, mean_width={s['mean_interval_width']:.6f}, "
                f"statuses={s['statuses']}"
            )
        return 0
    if not args.case or not args.out or args.draws <= 0 or args.start < 0:
        p.error("Running draws requires --case, --out, and --draws > 0, and --start >= 0 (or use --summary-only CSV ...).")
    if args.archived_noise and args.draws != 1:
        p.error("Archived noise parity requires exactly one draw.")
    run_cohort(resolve_repo(args.repo), args.case, args.start, args.draws, args.out, args.fit_seed, args.archived_noise)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
