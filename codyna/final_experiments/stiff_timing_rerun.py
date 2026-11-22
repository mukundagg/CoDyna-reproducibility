#!/usr/bin/env python3
"""Controlled macOS rerun of `stiff_oscillator.py` with 3 inference repeats.

Reuses the exact numerical routines from `stiff_oscillator.py` (pure NumPy/SciPy;
stiff_oscillator.py does not import codyna) under the codyna Python environment, following
the paper's timing protocol in Codyna_v3.tex (Appendix: Stiff-oscillator inference and
solver diagnostics):
  - Complete 24-candidate grid search (fit_seconds, fit_radau_steps, fit_rhs_calls)
  - 1 untimed warm-up filtering-and-smoothing pass at the selected parameters
  - 3 timed filtering-and-smoothing passes at the selected parameters (median reported)

Writes raw per-run rows to results/stiff_timing_rerun/replicates.csv and aggregated
metrics to results/stiff_timing_rerun/summary.csv.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

# Ensure repo root is importable so we reuse `stiff_oscillator.py` unmodified.
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import stiff_oscillator as so  # noqa: E402


def _sysctl_str(key: str) -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def gplfm_pass_custom_solver(
    stiffness: int,
    observed: np.ndarray,
    noise_sd: float,
    decay: float,
    scale: float,
    method_name: str,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, int, int]:
    """Run one GPLFM filtering-and-smoothing pass with custom solve_ivp settings."""
    sq = np.sqrt(np.mean(observed**2))
    su = np.sqrt(np.mean(so.force(so.TIME, stiffness) ** 2))
    drag = stiffness + 1
    diffusion = np.diag([0.0, 0.0, 2.0 * decay * scale**2])

    mean, cov = np.zeros(3), 1e-12 * np.eye(3)
    h = np.eye(3)[0]
    history = []
    substeps = 0
    evaluations = 0

    for index, (t, y) in enumerate(zip(so.TIME, observed)):
        cross = None
        if index:
            def moments(time, packed):
                q, speed, eta = packed[:3]
                a = stiffness * (1 + 300 * (sq * q) ** 2)
                jacobian = np.array([[0.0, 1.0, 0.0], [-a, -drag, -su / sq], [0.0, 0.0, -decay]])
                drift = [
                    speed,
                    so.force(time, stiffness) / sq
                    - drag * speed
                    - stiffness * (q + 100 * sq**2 * q**3)
                    - su * eta / sq,
                    -decay * eta,
                ]
                p, phi = packed[3:].reshape(2, 3, 3)
                return np.r_[
                    drift,
                    (jacobian @ p + p @ jacobian.T + diffusion).ravel(),
                    (jacobian @ phi).ravel(),
                ]

            sol = solve_ivp(
                moments,
                (t - so.DT, t),
                np.r_[mean, cov.ravel(), np.eye(3).ravel()],
                method=method_name,
                rtol=rtol,
                atol=atol,
            )
            if not sol.success:
                raise RuntimeError(sol.message)
            state = sol.y[:, -1]
            pred_cov, transition = state[3:].reshape(2, 3, 3)
            pred_mean = state[:3]
            pred_cov = (pred_cov + pred_cov.T) / 2.0
            substeps += len(sol.t) - 1
            evaluations += sol.nfev
            cross = cov @ transition.T
            mean, cov = pred_mean, pred_cov

        pred_mean, pred_cov = mean, cov
        mean, cov, _ = so.measurement(mean, cov, h, y / sq - mean[0], (noise_sd / sq) ** 2)
        history.append((mean, cov, pred_mean, pred_cov, cross))

    smoothed = [history[-1][0]]
    for i in range(len(history) - 2, -1, -1):
        following = history[i + 1]
        gain = np.linalg.solve(following[3], following[4].T).T
        smoothed.append(history[i][0] + gain @ (smoothed[-1] - following[2]))
    trajectory = np.array(smoothed[::-1])[:, [0, 1, 2]] * [sq, sq, su]
    return trajectory, substeps, evaluations


def run_benchmark(output_dir: Path, n_repeats: int = 3, stiffness_values=(10, 100, 1000)) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    py_ver = platform.python_version()
    np_ver = np.__version__
    import scipy  # noqa: PLC0415

    sp_ver = scipy.__version__
    pd_ver = pd.__version__
    codyna_ver = _package_version("codyna")

    metadata = {
        "machine": platform.machine(),
        "platform": platform.platform(),
        "macos_version": platform.mac_ver()[0],
        "cpu_brand": _sysctl_str("machdep.cpu.brand_string"),
        "logical_cpus": _sysctl_str("hw.ncpu"),
        "memory_bytes": _sysctl_str("hw.memsize"),
        "python_executable": sys.executable,
        "python_version": py_ver,
        "python_full": sys.version,
        "numpy_version": np_ver,
        "scipy_version": sp_ver,
        "pandas_version": pd_ver,
        "codyna_version": codyna_ver,
        "dt": so.DT,
        "n_samples": int(len(so.TIME)),
        "rtol": so.RTOL,
        "atol": so.ATOL,
        "n_grid_candidates": len(so.GRID),
        "n_inference_repeats": n_repeats,
        "stiffness_values": list(stiffness_values),
    }

    replicate_rows: list[dict] = []
    summary_rows: list[dict] = []
    candidate_audit: list[dict] = []
    selected_refs: dict[int, tuple[np.ndarray, np.ndarray, float, tuple[float, float], float]] = {}

    for stiffness in stiffness_values:
        truth, measured, sd = so.reference(stiffness)
        for method in ("CoDyna", "Nonlinear GPLFM"):
            is_codyna = method == "CoDyna"
            args = (method, stiffness, measured, sd)

            # 1) Complete 24-candidate parameter search
            t0 = perf_counter()
            candidates = []
            for pair in so.GRID:
                c0 = perf_counter()
                res = so.fit_candidate(*args, *pair)
                c_sec = perf_counter() - c0
                candidates.append((res, pair))
                candidate_audit.append(
                    {
                        "stiffness": stiffness,
                        "method": method,
                        "decay": pair[0],
                        "scale": pair[1],
                        "nll": float(res[0]),
                        "steps_raw": int(res[1]),
                        "radau_steps": 0 if is_codyna else int(res[1]),
                        "rhs_calls": int(res[2]),
                        "seconds": c_sec,
                    }
                )
            fit_seconds = perf_counter() - t0

            best_res, best = min(candidates, key=lambda row: row[0][0])
            fit_steps_raw = sum(r[0][1] for r in candidates)
            fit_radau_steps = 0 if is_codyna else fit_steps_raw
            fit_rhs_calls = sum(r[0][2] for r in candidates)
            fit_constraint_evals = len(so.GRID) * len(so.TIME) if is_codyna else 0

            # 2) Untimed warm-up filtering-and-smoothing pass at selected parameters
            w0 = perf_counter()
            warm_est, warm_steps, warm_calls = so.fit_candidate(*args, *best, smooth=True)
            warmup_seconds = perf_counter() - w0

            # 3) Three timed inference passes (forward filtering + RTS smoothing)
            inf_times_ms = []
            ref_errors = None
            for rep in range(1, n_repeats + 1):
                r0 = perf_counter()
                estimate, steps, calls = so.fit_candidate(*args, *best, smooth=True)
                inf_sec = perf_counter() - r0
                inf_ms = inf_sec * 1000.0
                inf_times_ms.append(inf_ms)

                errors = np.linalg.norm(estimate - truth, axis=0) / np.linalg.norm(truth, axis=0)
                if ref_errors is None:
                    ref_errors = errors
                else:
                    assert np.allclose(errors, ref_errors, rtol=0.0, atol=1e-15), (
                        f"Non-deterministic NRMSE across repeats for Lambda={stiffness}, {method}"
                    )

                inf_radau_steps = 0 if is_codyna else int(steps)
                inf_constraint_evals = len(so.TIME) if is_codyna else 0

                replicate_rows.append(
                    {
                        "stiffness": stiffness,
                        "method": method,
                        "repeat": rep,
                        "decay": best[0],
                        "scale": best[1],
                        "displacement_nrmse": float(errors[0]),
                        "velocity_nrmse": float(errors[1]),
                        "latent_nrmse": float(errors[2]),
                        "fit_seconds": fit_seconds,
                        "warmup_seconds": warmup_seconds,
                        "inference_seconds": inf_sec,
                        "inference_ms": inf_ms,
                        "fit_radau_steps": fit_radau_steps,
                        "fit_steps_script_raw": int(fit_steps_raw),
                        "fit_rhs_calls": int(fit_rhs_calls),
                        "fit_constraint_evals": fit_constraint_evals,
                        "inference_radau_steps": inf_radau_steps,
                        "inference_steps_script_raw": int(steps),
                        "inference_rhs_calls": int(calls),
                        "inference_constraint_evals": inf_constraint_evals,
                        "python_version": py_ver,
                        "numpy_version": np_ver,
                        "scipy_version": sp_ver,
                    }
                )

            inf_arr = np.array(inf_times_ms, dtype=float)
            inf_median_ms = float(np.median(inf_arr))
            inf_mean_ms = float(np.mean(inf_arr))
            inf_sd_ms = float(np.std(inf_arr, ddof=1)) if len(inf_arr) > 1 else 0.0

            summary_rows.append(
                {
                    "stiffness": stiffness,
                    "method": method,
                    "decay": best[0],
                    "scale": best[1],
                    "displacement_nrmse": float(ref_errors[0]),
                    "velocity_nrmse": float(ref_errors[1]),
                    "latent_nrmse": float(ref_errors[2]),
                    "fit_radau_steps": fit_radau_steps,
                    "fit_steps_script_raw": int(fit_steps_raw),
                    "fit_rhs_calls": int(fit_rhs_calls),
                    "fit_constraint_evals": fit_constraint_evals,
                    "inference_radau_steps": 0 if is_codyna else int(warm_steps),
                    "inference_steps_script_raw": int(warm_steps),
                    "inference_rhs_calls": int(warm_calls),
                    "inference_constraint_evals": len(so.TIME) if is_codyna else 0,
                    "fit_seconds": fit_seconds,
                    "warmup_seconds": warmup_seconds,
                    "search_plus_warmup_seconds": fit_seconds + warmup_seconds,
                    "inference_ms_r1": float(inf_arr[0]),
                    "inference_ms_r2": float(inf_arr[1]) if len(inf_arr) > 1 else float("nan"),
                    "inference_ms_r3": float(inf_arr[2]) if len(inf_arr) > 2 else float("nan"),
                    "inference_ms_median": inf_median_ms,
                    "inference_ms_mean": inf_mean_ms,
                    "inference_ms_sd": inf_sd_ms,
                    "inference_ms_min": float(np.min(inf_arr)),
                    "inference_ms_max": float(np.max(inf_arr)),
                    "end_to_end_seconds": fit_seconds + inf_median_ms / 1000.0,
                }
            )

            if not is_codyna:
                selected_refs[stiffness] = (truth, measured, sd, best, float(ref_errors[2]))

            print(
                f"[Lambda={stiffness:4d} | {method:15s}] best={best} "
                f"fit={fit_seconds:.3f}s inf_med={inf_median_ms:.2f}ms "
                f"(r={np.round(inf_arr, 2).tolist()}) "
                f"radau_fit={fit_radau_steps} rhs_fit={fit_rhs_calls} "
                f"radau_inf={0 if is_codyna else warm_steps} rhs_inf={warm_calls} "
                f"eta_nrmse={ref_errors[2]:.5f}",
                flush=True,
            )

    # 4) Post-timing solver sensitivity checks (tighter Radau and BDF at selected GPLFM params)
    solver_checks = []
    for stiffness, (truth, measured, sd, best, base_eta_nrmse) in selected_refs.items():
        tight_est, tight_steps, tight_calls = gplfm_pass_custom_solver(
            stiffness, measured, sd, best[0], best[1], "Radau", rtol=1e-7, atol=1e-10
        )
        tight_eta = float(
            np.linalg.norm(tight_est[:, 2] - truth[:, 2]) / np.linalg.norm(truth[:, 2])
        )
        bdf_est, bdf_steps, bdf_calls = gplfm_pass_custom_solver(
            stiffness, measured, sd, best[0], best[1], "BDF", rtol=1e-5, atol=1e-8
        )
        bdf_eta = float(
            np.linalg.norm(bdf_est[:, 2] - truth[:, 2]) / np.linalg.norm(truth[:, 2])
        )
        solver_checks.append(
            {
                "stiffness": stiffness,
                "base_latent_nrmse": base_eta_nrmse,
                "tight_radau_diff": tight_eta - base_eta_nrmse,
                "tight_radau_steps": tight_steps,
                "tight_radau_rhs": tight_calls,
                "bdf_diff": bdf_eta - base_eta_nrmse,
                "bdf_steps": bdf_steps,
                "bdf_rhs": bdf_calls,
            }
        )

    metadata["solver_checks"] = solver_checks

    pd.DataFrame(replicate_rows).to_csv(output_dir / "replicates.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(output_dir / "summary.csv", index=False)
    (output_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    pd.DataFrame(candidate_audit).to_csv(output_dir / "candidate_grid_audit.csv", index=False)

    print("\nSolver sensitivity checks:")
    for row in solver_checks:
        print(
            f"  Lambda={row['stiffness']:4d}: tight_radau_diff={row['tight_radau_diff']:+.3e} "
            f"bdf_diff={row['bdf_diff']:+.3e}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "results" / "stiff_timing_rerun",
        help="Output directory for replicates.csv and summary.csv",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Number of timed inference repeats")
    parser.add_argument(
        "--smoke", action="store_true", help="Quick smoke test on Lambda=10 only"
    )
    args = parser.parse_args()
    stiffness_values = (10,) if args.smoke else (10, 100, 1000)
    run_benchmark(args.output, n_repeats=args.repeats, stiffness_values=stiffness_values)


if __name__ == "__main__":
    main()
