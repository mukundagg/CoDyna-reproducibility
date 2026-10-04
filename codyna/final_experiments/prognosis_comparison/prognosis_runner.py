#!/usr/bin/env python3
"""Paired DPLR-UT versus particle-Monte-Carlo prognosis benchmark.

The raw Python modules in ``case_pipelines`` contain the final identification
and mapping pipelines.  Each seed executes one of those Python modules once and
shares the resulting fitted problem between DPLR-UT and Monte Carlo.  The
optional notebook is only a UI around this module; Python never executes it.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import re
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np
from tqdm.auto import tqdm


HERE = Path(__file__).resolve().parent
FINAL_DIR = HERE.parent
REPO_DIR = FINAL_DIR.parent
PROJECT_DIR = REPO_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

PAPER_CASES = (
    "dupont_known_mu",
    "dupont_unknown_mu",
    "fitzhugh_nagumo",
    "allen_cahn_known_eps2_sparse",
    "allen_cahn_unknown_eps2_sparse",
    "burgers_dense",
    "burgers_sparse",
)
CORRECTED_PDE_CASES = (
    "allen_cahn_known_eps2_sparse",
    "allen_cahn_unknown_eps2_sparse",
    "burgers_dense",
    "burgers_sparse",
)

CASE_PIPELINES = {case: HERE / "case_pipelines" / f"{case}.py" for case in PAPER_CASES}

# Bump these whenever the persisted experiment contract or the MC sampling
# protocol changes.  Source hashes below additionally invalidate checkpoints
# when a generated pipeline or an implementation file changes.
EXPERIMENT_SCHEMA_VERSION = 5
SPATIAL_UNCERTAINTY_SCHEMA_VERSION = 5
MC_SCHEMA_VERSION = 3

CASE_LABELS = {
    "dupont_known_mu": "Dupont — known mu",
    "dupont_unknown_mu": "Dupont — unknown mu",
    "fitzhugh_nagumo": "FitzHugh–Nagumo",
    "allen_cahn_known_eps2_sparse": "Allen–Cahn — known eps2 (sparse)",
    "allen_cahn_unknown_eps2_sparse": "Allen–Cahn — unknown eps2 (sparse)",
    "burgers_dense": "Inviscid Burgers — dense",
    "burgers_sparse": "Inviscid Burgers — sparse",
}


def _sha256_files(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        resolved = path.resolve()
        digest.update(str(resolved).encode("utf-8"))
        digest.update(b"\0")
        digest.update(resolved.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _pipeline_sha256(case: str) -> str:
    return _sha256_files([CASE_PIPELINES[case]])


def _implementation_sha256() -> str:
    """Fingerprint code that constructs and propagates the PDE posterior."""
    return _sha256_files(
        [
            Path(__file__),
            PROJECT_DIR / "codyna" / "model" / "inferrer.py",
            PROJECT_DIR / "codyna" / "estimators" / "spatial_kalman.py",
        ]
    )


def _update_array_digest(digest: Any, name: str, value: Any) -> None:
    array = np.ascontiguousarray(np.asarray(value))
    digest.update(name.encode("utf-8"))
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def _problem_input_fingerprint(
    problem: "PrognosisProblem",
    *,
    seed: int,
    n_particles: int,
    batch_size: int,
) -> str:
    """Hash every serialisable input shared by DPLR and particle MC."""
    digest = hashlib.sha256()
    digest.update(problem.case.encode("utf-8"))
    digest.update(
        f"seed={seed};particles={n_particles};batch={batch_size}".encode("ascii")
    )
    for name in ("trajectory", "c_mean", "Sigma_c", "P0_z", "Q_z"):
        _update_array_digest(digest, name, getattr(problem, name))
    for name in sorted(problem.truth):
        _update_array_digest(digest, f"truth:{name}", problem.truth[name])
    digest.update(repr(sorted(problem.state_sources.items())).encode("utf-8"))
    digest.update(repr(sorted(problem.diagnostic_sources.items())).encode("utf-8"))
    digest.update(repr(problem.eta_source).encode("utf-8"))
    digest.update(
        json.dumps(problem.metadata, sort_keys=True, default=str).encode("utf-8")
    )
    return digest.hexdigest()


Source = tuple[str, Any]


@dataclass
class PrognosisProblem:
    """Everything needed to propagate both UQ approximations fairly."""

    case: str
    trajectory: np.ndarray
    truth: dict[str, np.ndarray]
    state_sources: dict[str, Source]
    eta_source: Source
    c_mean: np.ndarray
    Sigma_c: np.ndarray
    P0_z: np.ndarray
    Q_z: np.ndarray
    step_fn: Callable[[int, Any, Any], Any]
    derived_fns: dict[str, Callable[[int, Any, Any], Any]]
    scales: dict[str, float]
    eta_scale: float
    diagnostic_sources: dict[str, Source] = field(default_factory=dict)
    rank: int | None = None
    max_var: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        self.trajectory = np.asarray(self.trajectory, dtype=np.float64)
        self.c_mean = np.asarray(self.c_mean, dtype=np.float64).reshape(-1)
        self.Sigma_c = np.asarray(self.Sigma_c, dtype=np.float64)
        self.P0_z = np.asarray(self.P0_z, dtype=np.float64)
        self.Q_z = np.asarray(self.Q_z, dtype=np.float64)
        if self.trajectory.ndim != 2 or self.trajectory.shape[0] < 2:
            raise ValueError(
                "trajectory must have shape (time, state) with at least two steps"
            )
        nz = self.trajectory.shape[1]
        if self.P0_z.shape != (nz, nz) or self.Q_z.shape != (nz, nz):
            raise ValueError("P0_z and Q_z must match the integrable state dimension")
        if self.Sigma_c.shape != (self.c_mean.size, self.c_mean.size):
            raise ValueError("Sigma_c must match c_mean")
        if set(self.state_sources) - set(self.truth):
            raise ValueError("every scored state needs a truth trajectory")
        if set(self.diagnostic_sources) - set(self.truth):
            raise ValueError("every diagnostic needs a truth trajectory")
        if (set(self.state_sources) | set(self.diagnostic_sources)) - set(self.scales):
            raise ValueError(
                "every scored state and diagnostic needs a normalization scale"
            )
        for name, arr in self.truth.items():
            value = np.asarray(arr, dtype=np.float64)
            if value.shape[0] != self.trajectory.shape[0]:
                raise ValueError(f"truth '{name}' has an incompatible time dimension")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"truth '{name}' contains non-finite values")
        if not np.all(np.isfinite(self.trajectory)):
            raise ValueError("nominal trajectory contains non-finite values")


def _safe_scale(value: Any) -> float:
    scale = float(np.std(np.asarray(value, dtype=np.float64)))
    return scale if np.isfinite(scale) and scale > 1e-12 else 1.0


def _gaussian_crps(mu: Any, std: Any, truth: Any) -> float:
    from scipy.special import erf

    mu = np.asarray(mu, dtype=np.float64).ravel()
    std = np.maximum(np.asarray(std, dtype=np.float64).ravel(), 1e-12)
    truth = np.asarray(truth, dtype=np.float64).ravel()
    z = (truth - mu) / std
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z**2) / np.sqrt(2.0 * np.pi)
    return float(
        np.mean(std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi)))
    )


def _identification_metrics(case: str, g: Mapping[str, Any]) -> dict[str, Any]:
    """Reproduce the held-out identification definitions used by ablation_runner."""
    train_idx = int(g["train_idx"])
    if case == "allen_cahn_known_eps2_sparse":
        mean = np.asarray(g["result"].mean)
        cov = np.asarray(g["result"].cov)
        u_true = np.asarray(g["u_true_sparse"])
        eta_true = np.asarray(g["eta_obs_sparse"])
        uxx_true = np.asarray(g["u_xx_true_sparse"])
        ut_true = float(g["EPS2"]) * uxx_true + 5.0 * u_true - eta_true
        eta_pred, eta_std = mean[:, :, 2], np.sqrt(np.maximum(cov[:, :, 2, 2], 1e-12))
        states = (
            ("u", mean[:, :, 0], u_true, cov[:, :, 0, 0]),
            ("u_t", mean[:, :, 1], ut_true, cov[:, :, 1, 1]),
        )
    elif case == "allen_cahn_unknown_eps2_sparse":
        mean, cov = np.asarray(g["mean_id"]), np.asarray(g["cov_id"])
        u_true, eta_true = np.asarray(g["id_u_sparse"]), np.asarray(g["id_eta_sparse"])
        uxx_true = np.asarray(g["u_xx_true_sparse"])
        ut_true = float(g["EPS2"]) * uxx_true + 5.0 * u_true - eta_true
        eta_pred = np.asarray(g["eta_cubic"])
        eta_std = np.asarray(g["eta_cubic_std"])
        states = (
            ("u", mean[:, :, 0], u_true, cov[:, :, 0, 0]),
            ("u_t", mean[:, :, 1], ut_true, cov[:, :, 1, 1]),
        )
    elif case in ("burgers_dense", "burgers_sparse"):
        mean, cov = np.asarray(g["mean_id"]), np.asarray(g["cov_id"])
        if case.endswith("sparse"):
            u_true, ux_true, eta_true = (
                np.asarray(g[name])
                for name in ("id_u_sparse", "id_ux_sparse", "id_eta_sparse")
            )
        else:
            u_true, ux_true, eta_true = (
                np.asarray(g[name]) for name in ("id_u", "id_ux", "id_eta")
            )
        eta_pred, eta_std = mean[:, :, 3], np.sqrt(np.maximum(cov[:, :, 3, 3], 1e-12))
        states = (
            ("u", mean[:, :, 0], u_true, cov[:, :, 0, 0]),
            ("u_t", mean[:, :, 1], -eta_true, cov[:, :, 1, 1]),
            ("u_x", mean[:, :, 2], ux_true, cov[:, :, 2, 2]),
        )
    else:
        return {}

    test = np.s_[..., train_idx:]
    state_nrmse, state_crps = [], []
    out: dict[str, Any] = {"identification_train_idx": train_idx}
    for name, pred, truth, variance in states:
        nrmse = _fixed_nrmse(np.asarray(pred)[test], np.asarray(truth)[test])
        crps = _gaussian_crps(
            np.asarray(pred)[test],
            np.sqrt(np.maximum(np.asarray(variance)[test], 1e-12)),
            np.asarray(truth)[test],
        )
        out[f"id_{name}_nrmse"] = nrmse
        out[f"id_{name}_crps"] = crps
        state_nrmse.append(nrmse)
        state_crps.append(crps)
    out.update(
        {
            "id_common_state_nrmse": float(np.mean(state_nrmse)),
            "id_common_state_crps": float(np.mean(state_crps)),
            "id_eta_nrmse": _fixed_nrmse(eta_pred[test], eta_true[test]),
            "id_eta_crps": _gaussian_crps(
                eta_pred[test], eta_std[test], eta_true[test]
            ),
            "id_state_names": ",".join(state[0] for state in states),
        }
    )
    if case == "allen_cahn_unknown_eps2_sparse":
        out.update(
            {
                "eps2_hat": float(g["EPS2_learned"]),
                "eps2_std": float(g["EPS2_learned_std"]),
            }
        )
    if case.startswith("allen_cahn") and "mapper_result" in g:
        out["mapper_coefficient"] = float(
            np.asarray(g["mapper_result"].active_weights).reshape(-1)[0]
        )
        out["mapper_coefficient_variance"] = float(
            np.asarray(g["mapper_result"].active_variances).reshape(-1)[0]
        )
    if case.startswith("burgers"):
        out["mapper_coefficient"] = float(
            np.asarray(g["mapper_result"].active_weights).reshape(-1)[0]
        )
        out["mapper_coefficient_variance"] = float(
            np.asarray(g["mapper_result"].active_variances).reshape(-1)[0]
        )
        if "BURGERS_MAPPER_REFIT" in g:
            refit = g["BURGERS_MAPPER_REFIT"]
            out.update(
                {
                    "mapper_refit_smooth_threshold": float(refit.smooth_threshold),
                    "mapper_refit_n_selected": int(refit.n_selected),
                    "mapper_refit_selected_fraction": float(refit.selected_fraction),
                    "mapper_refit_weighted_residual_scale": float(
                        refit.weighted_residual_scale
                    ),
                }
            )
        out["identification_posterior_samples"] = int(
            g.get("IDENTIFICATION_POSTERIOR_SAMPLES", 0)
        )
    return out


def _contribution_summary(value: Any) -> dict[str, float]:
    arr = np.asarray(value, dtype=np.float64)
    return {
        name: float(fn(arr))
        for name, fn in (
            ("min", np.min),
            ("median", np.median),
            ("mean", np.mean),
            ("max", np.max),
        )
    }


def _spatial_uncertainty(case: str, g: Mapping[str, Any]) -> dict[str, Any]:
    """Standard sidecar payload for the three spatial-injection ID cases."""
    if case == "allen_cahn_unknown_eps2_sparse":
        return {
            "schema_version": SPATIAL_UNCERTAINTY_SCHEMA_VERSION,
            "applicable": False,
            "reason": "No spatial pseudo-measurement is used in the unknown-eps2 identification model.",
        }
    if case not in ("allen_cahn_known_eps2_sparse", "burgers_dense", "burgers_sparse"):
        return {
            "schema_version": SPATIAL_UNCERTAINTY_SCHEMA_VERSION,
            "applicable": False,
            "reason": "Not a corrected PDE spatial-identification case.",
        }

    gamma2 = float(g["_gamma2"])
    operator = np.asarray(g["_operator_error"], dtype=np.float64)
    indices = np.asarray(g["_stencil_indices"], dtype=int)
    if case == "allen_cahn_known_eps2_sparse":
        cov = np.asarray(g["result"].cov)
        weights = np.asarray(g["_physics_weights"], dtype=np.float64)
        sigma = np.sum(weights[:, :, None] ** 2 * cov[indices, :, 0, 0], axis=1)
        base = float(np.asarray(g["R"])[1, 1])
        rows = {
            "pde_balance": {
                "Sigma_spl": _contribution_summary(sigma),
                "R_phys": _contribution_summary(
                    base + gamma2 * operator[:, None] + sigma
                ),
            }
        }
    else:
        import jax
        import jax.numpy as jnp

        cov = np.asarray(g["cov_id"])
        mean = np.asarray(g["mean_id"])
        local_mean = mean[:, :, 0][indices].transpose(0, 2, 1)
        local_var = cov[:, :, 0, 0][indices].transpose(0, 2, 1)
        flat_mean, flat_var = local_mean.reshape(-1, 3), local_var.reshape(-1, 3)
        central_weights = np.asarray(
            g.get("_ux_weights", g.get("_central_weights")), dtype=np.float64
        )
        flat_weights = np.repeat(central_weights, mean.shape[1], axis=0)
        product_var = np.asarray(
            jax.vmap(g["burgers_local_product_moments"])(
                jnp.asarray(flat_mean),
                jax.vmap(jnp.diag)(jnp.asarray(flat_var)),
                jnp.asarray(flat_weights),
            )[1]
        ).reshape(mean.shape[0], mean.shape[1])
        if case == "burgers_dense":
            ux_var = np.sum(
                central_weights[:, :, None] ** 2 * cov[indices, :, 0, 0], axis=1
            )
            base_pde, base_ux = (
                float(np.asarray(g["R"])[1, 1]),
                float(np.asarray(g["R"])[2, 2]),
            )
        else:
            hl, hr = np.asarray(g["_dx_left_np"]), np.asarray(g["_dx_right_np"])
            ux_moments = jax.vmap(
                lambda m, v, left, right: g["local_unscented_moments"](
                    m, jnp.diag(v), lambda values: g["_local_ux"](values, left, right)
                )
            )(
                jnp.asarray(flat_mean),
                jnp.asarray(flat_var),
                jnp.asarray(np.repeat(hl, mean.shape[1])),
                jnp.asarray(np.repeat(hr, mean.shape[1])),
            )
            ux_mean = np.asarray(ux_moments[0]).reshape(mean.shape[0], mean.shape[1])
            ux_var = np.asarray(ux_moments[1]).reshape(mean.shape[0], mean.shape[1])
            base_pde = float(g["_R_pde"])
            base_ux = float(g["_R_ux_base"]) * (
                1.0 + (np.abs(ux_mean) / float(g["_ux_scale"])) ** 2
            )
        common_ux = gamma2 * operator[:, None]
        common_product = common_ux * (mean[:, :, 0] ** 2 + cov[:, :, 0, 0])
        rows = {
            "pde_balance": {
                "R_phys": _contribution_summary(np.full_like(product_var, base_pde))
            },
            "mapper_product": {
                "Sigma_spl": _contribution_summary(product_var),
                "gamma2_E_product": _contribution_summary(common_product),
            },
            "ux": {
                "Sigma_spl": _contribution_summary(ux_var),
                "R_phys": _contribution_summary(base_ux + common_ux + ux_var),
            },
        }
    if case == "allen_cahn_known_eps2_sparse" and "_dxx_fit" in g:
        dxx_fit = g["_dxx_fit"]
        operator_metadata = {
            "spatial_operator": "periodic_fourier_gcv",
            "kernel_length_scale": None,
            "fourier_modes": int(dxx_fit.modes),
            "fourier_regularization": float(dxx_fit.regularization),
            "fourier_gcv": float(dxx_fit.gcv),
            "fourier_effective_df": float(dxx_fit.effective_df),
        }
    else:
        operator_metadata = {
            "spatial_operator": "local_stencil_gp_error",
            "kernel_length_scale": float(g["_kernel_length_scale"]),
        }
    return {
        "schema_version": SPATIAL_UNCERTAINTY_SCHEMA_VERSION,
        "applicable": True,
        **operator_metadata,
        "gamma2": gamma2,
        "gamma2_E_L": _contribution_summary(gamma2 * operator),
        "rows": rows,
        "covariance_source": "final_smoother_marginals",
    }


def _fixed_nrmse(pred: Any, truth: Any, scale: float | None = None) -> float:
    """Paper Eq. (31): ||prediction - truth||_2 / ||truth||_2.

    ``scale`` remains accepted for compatibility with existing problem objects;
    it is deliberately not used in the paper metric.
    """
    del scale
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    denominator = float(np.linalg.norm(t.ravel()))
    return float(np.linalg.norm((p - t).ravel()) / max(denominator, 1e-12))


def _source_nominal(problem: PrognosisProblem, source: Source) -> np.ndarray:
    kind, key = source
    if kind == "state_all":
        return problem.trajectory
    if kind == "state":
        return problem.trajectory[:, int(key)]
    if kind == "derived":
        fn = problem.derived_fns[str(key)]
        return np.asarray(
            [
                fn(k, problem.trajectory[k], problem.c_mean)
                for k in range(len(problem.trajectory))
            ],
            dtype=np.float64,
        )
    raise ValueError(f"unknown source kind: {kind}")


def _source_dplr(
    uq: Mapping[str, Any], source: Source
) -> tuple[np.ndarray, np.ndarray]:
    kind, key = source
    if kind == "state_all":
        return np.asarray(uq["ut_mean_state"]), np.asarray(uq["std_state"])
    if kind == "state":
        idx = int(key)
        return np.asarray(uq["ut_mean_state"])[:, idx], np.asarray(uq["std_state"])[
            :, idx
        ]
    name = str(key)
    return np.asarray(uq["mean_derived"][name]), np.asarray(uq["std_derived"][name])


def _source_particles(mc: Mapping[str, Any], source: Source) -> np.ndarray:
    kind, key = source
    if kind == "state_all":
        return np.asarray(mc["samples_state"])
    if kind == "state":
        return np.asarray(mc["samples_state"])[:, :, int(key)]
    return np.asarray(mc["samples_derived"][str(key)])


def _source_mc_ensemble_mean(mc: Mapping[str, Any], source: Source) -> np.ndarray:
    """Extract the empirical particle mean for convergence diagnostics."""
    kind, key = source
    if kind == "state_all":
        return np.asarray(mc["ensemble_mean_state"])
    if kind == "state":
        return np.asarray(mc["ensemble_mean_state"])[:, int(key)]
    return np.asarray(mc["ensemble_mean_derived"][str(key)])


def _mean_metric(values: Iterable[float]) -> float:
    vals = np.asarray(list(values), dtype=np.float64)
    return float(np.mean(vals)) if vals.size else float("nan")


class _StepProgress:
    """Count model time steps without counting every sigma point/particle."""

    def __init__(
        self, fn: Callable, total: int, desc: str, disable: bool, position: int
    ):
        self.fn = fn
        self.last_k = -1
        self.bar = tqdm(
            total=max(total - 1, 0),
            desc=desc,
            leave=False,
            disable=disable,
            position=position,
        )

    def __call__(self, k: int, z: Any, c: Any) -> Any:
        if int(k) > self.last_k:
            self.bar.update(int(k) - self.last_k)
            self.last_k = int(k)
        return self.fn(k, z, c)

    def close(self) -> None:
        self.bar.close()


def _concat_particle_batches(
    parts: list[Mapping[str, Any]], nominal: Mapping[str, Any]
) -> dict[str, Any]:
    samples_state = np.concatenate(
        [np.asarray(p["samples_state"]) for p in parts], axis=0
    )
    samples_coeff = np.concatenate(
        [np.asarray(p["samples_coeff"]) for p in parts], axis=0
    )
    names = nominal.get("samples_derived", {}).keys()
    samples_derived = {
        name: np.concatenate(
            [np.asarray(p["samples_derived"][name]) for p in parts], axis=0
        )
        for name in names
    }
    return {
        "samples_state": samples_state,
        "samples_coeff": samples_coeff,
        "samples_derived": samples_derived,
        "mean_state": np.asarray(nominal["mean_state"]),
        "mean_derived": nominal["mean_derived"],
        "ensemble_mean_state": np.mean(samples_state, axis=0),
        "std_state": np.std(samples_state, axis=0, ddof=1),
        "ensemble_mean_derived": {
            k: np.mean(v, axis=0) for k, v in samples_derived.items()
        },
        "std_derived": {
            k: np.std(v, axis=0, ddof=1) for k, v in samples_derived.items()
        },
    }


def particle_rollout_batched(
    problem: PrognosisProblem,
    n_particles: int,
    seed: int,
    batch_size: int,
    quiet: bool,
    position: int = 3,
) -> dict[str, Any]:
    from codyna.model.inferrer import particle_rollout_prognosis

    sizes = [
        min(batch_size, n_particles - start)
        for start in range(0, n_particles, batch_size)
    ]
    seed_sequence = np.random.SeedSequence(int(seed)).spawn(len(sizes))
    parts: list[Mapping[str, Any]] = []
    nominal: Mapping[str, Any] | None = None
    batches = tqdm(
        list(zip(sizes, seed_sequence)),
        desc=f"{problem.case}: MC particle batches",
        leave=False,
        disable=quiet,
        position=position,
    )
    for batch_index, (size, child_seed) in enumerate(batches):
        step = _StepProgress(
            problem.step_fn,
            len(problem.trajectory),
            f"MC batch {batch_index + 1}/{len(sizes)} time",
            quiet,
            position + 1,
        )
        try:
            out = particle_rollout_prognosis(
                z0_mean=problem.trajectory[0],
                P0_z=problem.P0_z,
                c_mean=problem.c_mean,
                Sigma_c=problem.Sigma_c,
                step_fn=step,
                n_steps=len(problem.trajectory),
                Q_z=problem.Q_z,
                derived_fns=problem.derived_fns,
                n_particles=size,
                seed=int(child_seed.generate_state(1)[0]),
                show_progress=False,
            )
        finally:
            step.close()
        parts.append(out)
        nominal = out
        batches.set_postfix(particles=sum(p["samples_state"].shape[0] for p in parts))
    if nominal is None:
        raise ValueError("n_particles must be positive")
    return _concat_particle_batches(parts, nominal)


def evaluate_problem(
    problem: PrognosisProblem,
    seed: int,
    n_particles: int = 500,
    batch_size: int = 100,
    quiet: bool = False,
    figure_artifact_path: str | Path | None = None,
    identification_figure_fields: Mapping[str, Any] | None = None,
    figure_axes: tuple[Any, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run both propagation methods and return two paired paper rows."""
    from codyna.model.inferrer import crps_ensemble, crps_gaussian, dplr_ut_uq

    problem.validate()
    nominal = {
        name: _source_nominal(problem, src)
        for name, src in problem.state_sources.items()
    }
    diagnostic_nominal = {
        name: _source_nominal(problem, src)
        for name, src in problem.diagnostic_sources.items()
    }
    eta_nominal = _source_nominal(problem, problem.eta_source)
    nominal_state_nrmse = _mean_metric(
        _fixed_nrmse(nominal[name], problem.truth[name], problem.scales[name])
        for name in problem.state_sources
    )
    nominal_eta_nrmse = _fixed_nrmse(
        eta_nominal, problem.truth["eta"], problem.eta_scale
    )
    nominal_diagnostic_nrmse = {
        name: _fixed_nrmse(values, problem.truth[name], problem.scales[name])
        for name, values in diagnostic_nominal.items()
    }

    dplr_step = _StepProgress(
        problem.step_fn,
        len(problem.trajectory),
        f"{problem.case}: DPLR-UT time",
        quiet,
        3,
    )
    t0 = time.perf_counter()
    try:
        uq = dplr_ut_uq(
            trajectory=problem.trajectory,
            step_fn=dplr_step,
            c_mean=problem.c_mean,
            Sigma_c=problem.Sigma_c,
            P0_z=problem.P0_z,
            Q_z=problem.Q_z,
            rank=problem.rank,
            max_var=problem.max_var,
            derived_fns=problem.derived_fns,
        )
    finally:
        dplr_step.close()
    dplr_seconds = time.perf_counter() - t0

    dplr_state_crps = _mean_metric(
        crps_gaussian(*_source_dplr(uq, src), problem.truth[name])
        for name, src in problem.state_sources.items()
    )
    dplr_state_nrmse = _mean_metric(
        _fixed_nrmse(_source_dplr(uq, src)[0], problem.truth[name])
        for name, src in problem.state_sources.items()
    )
    d_eta_mean, d_eta_std = _source_dplr(uq, problem.eta_source)
    dplr_eta_nrmse = _fixed_nrmse(d_eta_mean, problem.truth["eta"])
    dplr_eta_crps = crps_gaussian(d_eta_mean, d_eta_std, problem.truth["eta"])
    dplr_diagnostic_nrmse = {
        name: _fixed_nrmse(_source_dplr(uq, src)[0], problem.truth[name])
        for name, src in problem.diagnostic_sources.items()
    }
    dplr_diagnostic_crps = {
        name: crps_gaussian(*_source_dplr(uq, src), problem.truth[name])
        for name, src in problem.diagnostic_sources.items()
    }

    t0 = time.perf_counter()
    mc = particle_rollout_batched(problem, n_particles, seed, batch_size, quiet)
    mc_seconds = time.perf_counter() - t0
    mc_state_crps = _mean_metric(
        crps_ensemble(_source_particles(mc, src), problem.truth[name])
        for name, src in problem.state_sources.items()
    )
    mc_eta_samples = _source_particles(mc, problem.eta_source)
    mc_eta_crps = crps_ensemble(mc_eta_samples, problem.truth["eta"])
    mc_diagnostic_crps = {
        name: crps_ensemble(_source_particles(mc, src), problem.truth[name])
        for name, src in problem.diagnostic_sources.items()
    }
    mc_ensemble_state_nrmse = _mean_metric(
        _fixed_nrmse(_source_mc_ensemble_mean(mc, src), problem.truth[name])
        for name, src in problem.state_sources.items()
    )
    mc_ensemble_eta_nrmse = _fixed_nrmse(
        _source_mc_ensemble_mean(mc, problem.eta_source), problem.truth["eta"]
    )
    mc_ensemble_diagnostic_nrmse = {
        name: _fixed_nrmse(_source_mc_ensemble_mean(mc, src), problem.truth[name])
        for name, src in problem.diagnostic_sources.items()
    }

    if figure_artifact_path is not None:
        if identification_figure_fields is None or figure_axes is None:
            raise ValueError(
                "figure artifact output requires identification fields and (x, t) axes"
            )
        from corrected_pde_figures import prognosis_figure_fields, write_figure_artifact

        write_figure_artifact(
            figure_artifact_path,
            case=problem.case,
            seed=seed,
            identification=identification_figure_fields,
            prognosis=prognosis_figure_fields(problem, uq),
            x=figure_axes[0],
            t=figure_axes[1],
        )

    base = {
        "case": problem.case,
        "setting": CASE_LABELS[problem.case],
        "seed": int(seed),
        "n_particles": int(n_particles),
        "nominal_state_nrmse": nominal_state_nrmse,
        "nominal_eta_nrmse": nominal_eta_nrmse,
        "state_names": ",".join(problem.state_sources),
        "diagnostic_names": ",".join(problem.diagnostic_sources),
        "variance_cap": None if problem.max_var is None else float(problem.max_var),
        "coefficient_parameterization": problem.metadata.get(
            "coefficient_parameterization", "linear"
        ),
        "prognosis_integrator": problem.metadata.get(
            "prognosis_integrator", "case-default"
        ),
        "nrmse_definition": "l2-norm-ratio",
    }
    if "forcing_evaluation" in problem.metadata:
        base["forcing_evaluation"] = str(problem.metadata["forcing_evaluation"])
    if "recovered_flux_coefficient" in problem.metadata:
        base["recovered_flux_coefficient"] = float(
            problem.metadata["recovered_flux_coefficient"]
        )
    if "pointwise_mapper_coefficient" in problem.metadata:
        base["pointwise_mapper_coefficient"] = float(
            problem.metadata["pointwise_mapper_coefficient"]
        )
    if "flux_coefficient_source" in problem.metadata:
        base["flux_coefficient_source"] = str(
            problem.metadata["flux_coefficient_source"]
        )
    for key in (
        "mapper_coefficient_variance",
        "mapper_refit_smooth_threshold",
        "mapper_refit_n_selected",
        "mapper_refit_selected_fraction",
        "mapper_refit_weighted_residual_scale",
    ):
        if key in problem.metadata:
            base[key] = problem.metadata[key]
    dplr_row = {
        **base,
        "method": "CoDyna DPLR-UT",
        "crps_kind": "Gaussian marginal",
        "state_nrmse": dplr_state_nrmse,
        "eta_nrmse": dplr_eta_nrmse,
        "state_crps": dplr_state_crps,
        "eta_crps": dplr_eta_crps,
        "rollout_seconds": dplr_seconds,
        "paired_nrmse_difference": dplr_state_nrmse - mc_ensemble_state_nrmse,
    }
    for name in problem.diagnostic_sources:
        dplr_row[f"{name}_nrmse"] = dplr_diagnostic_nrmse[name]
        dplr_row[f"{name}_crps"] = dplr_diagnostic_crps[name]
    mc_row = {
        **base,
        "method": f"CoDyna Particle MC ({n_particles})",
        "crps_kind": "Empirical ensemble",
        "state_nrmse": mc_ensemble_state_nrmse,
        "eta_nrmse": mc_ensemble_eta_nrmse,
        "state_crps": mc_state_crps,
        "eta_crps": mc_eta_crps,
        "rollout_seconds": mc_seconds,
        "paired_nrmse_difference": mc_ensemble_state_nrmse - dplr_state_nrmse,
        "mc_ensemble_state_nrmse": mc_ensemble_state_nrmse,
        "mc_ensemble_eta_nrmse": mc_ensemble_eta_nrmse,
    }
    for name in problem.diagnostic_sources:
        mc_row[f"{name}_nrmse"] = mc_ensemble_diagnostic_nrmse[name]
        mc_row[f"{name}_crps"] = mc_diagnostic_crps[name]
        mc_row[f"mc_ensemble_{name}_nrmse"] = mc_ensemble_diagnostic_nrmse[name]
    return [dplr_row, mc_row]


def _mapper_theta(g: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mapper = g["mapper_result"]
    weights = np.asarray(mapper.active_weights, dtype=np.float64).reshape(-1)
    variances = np.asarray(mapper.active_variances, dtype=np.float64).reshape(-1)
    names = np.asarray(mapper.active_names, dtype=object)
    if weights.size == 0:
        raise ValueError("mapper selected no active terms")
    return weights, np.diag(np.maximum(variances, 1e-16)), names


def _monomial_exponents(names: Iterable[Any]) -> np.ndarray:
    out = []
    for name in names:
        match = re.search(r"\^(\d+)", str(name))
        out.append(int(match.group(1)) if match else 1)
    return np.asarray(out, dtype=np.float64)


def _learned_spatial_q(g: Mapping[str, Any]) -> np.ndarray:
    from codyna.library.builder import discretize_lti_van_loan
    from codyna.model.inferrer import make_lrd_noise
    import jax.numpy as jnp

    samples = g.get("param_samples", g.get("param_samples_id"))
    lib = g["lib"]
    # Positive scale posteriors can be strongly right-skewed.  Their arithmetic
    # mean is not a stable plug-in value for a covariance model and can make Qd
    # overflow even when the posterior bulk is well behaved.  Identification
    # already uses posterior medians for these parameters; prognosis must use
    # the same robust summary.
    lmbda = float(
        np.median(np.asarray(samples["lambda_samples"], dtype=np.float64)[:, 0])
    )
    sigma = float(
        np.median(np.asarray(samples["sigma_samples"], dtype=np.float64)[:, 0])
    )
    if not np.isfinite(lmbda) or lmbda <= 0.0:
        raise FloatingPointError(f"invalid posterior-median lambda: {lmbda}")
    if not np.isfinite(sigma) or sigma < 0.0:
        raise FloatingPointError(f"invalid posterior-median sigma: {sigma}")
    F, L, Q = lib.components[0].matrices(jnp.float64(lmbda), jnp.float64(sigma))
    _, Qd = discretize_lti_van_loan(float(g["dt"]), F, L, Q)
    qd = float(np.asarray(Qd)[0, 0])
    if not np.isfinite(qd) or qd < 0.0:
        raise FloatingPointError(f"invalid learned spatial process variance: {qd}")
    dense, _ = make_lrd_noise(np.asarray(g["x_vec"]), q_d=qd, rank=8, method="fourier")
    return np.asarray(dense, dtype=np.float64)


def _dupont_problem(
    case: str, g: Mapping[str, Any], unknown_mu: bool
) -> PrognosisProblem:
    import jax.numpy as jnp

    truth = np.asarray(g["prog_truth_keep"], dtype=np.float64)
    trajectory = np.column_stack([g["q_roll_keep"], g["qdot_roll_keep"]])
    if unknown_mu:
        c_mean = np.asarray(g["c_mean_ut"], dtype=np.float64)
        Sigma = np.asarray(g["Sigma_c_ut"], dtype=np.float64)
        step_fn = g["dupont_step_ut"]
        derived = {"qddot": g["qddot_ut"], "eta": g["eta_ut"]}
    else:
        weights, Sigma, _ = _mapper_theta(g)
        B_mean = float(weights[0])
        c_mean = np.array([B_mean], dtype=np.float64)
        A, C, D, mu = map(float, (g["A"], g["C"], g["D"], g["mu"]))
        tau = np.asarray(g["prog_tau_keep"], dtype=np.float64)
        dt = float(g["dt"])

        def accel(k: int, z: Any, c: Any) -> Any:
            qdot = z[1]
            B = c[0]
            s = jnp.where(
                jnp.abs(qdot) > 1e-7, jnp.sign(qdot), jnp.sign(tau[k] - B * qdot)
            )
            s = jnp.where(s == 0.0, 1.0, s)
            return (tau[k] - B * qdot - mu * D * s) / (A + mu * C * s)

        def rhs(k: int, z: Any, c: Any) -> Any:
            return jnp.array([z[1], accel(k, z, c)], dtype=jnp.float64)

        def step_fn(k: int, z: Any, c: Any) -> Any:
            h = dt
            k1 = rhs(k, z, c)
            k2 = rhs(k, z + 0.5 * h * k1, c)
            k3 = rhs(k, z + 0.5 * h * k2, c)
            k4 = rhs(min(k + 1, len(tau) - 1), z + h * k3, c)
            return z + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

        derived = {
            "qddot": accel,
            "eta": lambda k, z, c: c[0] * z[1],
        }
    id_truth = np.asarray(g.get("truth_id", truth), dtype=np.float64)
    scales = {
        name: _safe_scale(id_truth[:, i])
        for i, name in enumerate(("q", "qdot", "qddot"))
    }
    return PrognosisProblem(
        case=case,
        trajectory=trajectory,
        truth={
            "q": truth[:, 0],
            "qdot": truth[:, 1],
            "qddot": truth[:, 2],
            "eta": truth[:, 3],
        },
        state_sources={
            "q": ("state", 0),
            "qdot": ("state", 1),
            "qddot": ("derived", "qddot"),
        },
        eta_source=("derived", "eta"),
        c_mean=c_mean,
        Sigma_c=Sigma,
        P0_z=np.zeros((2, 2)),
        Q_z=np.zeros((2, 2)),
        step_fn=step_fn,
        derived_fns=derived,
        scales=scales,
        eta_scale=_safe_scale(id_truth[:, 3]),
        max_var=4.0 * float(np.var(trajectory)),
    )


def _fhn_problem(g: Mapping[str, Any]) -> PrognosisProblem:
    trajectory = np.column_stack([g["v_virtual"], g["w_virtual"]])
    truth = {
        "v": np.asarray(g["prog_v"]),
        "vdot": np.asarray(g["prog_v_dot"]),
        "w": np.asarray(g["prog_w"]),
        "wdot": np.asarray(g["prog_w_dot"]),
        "eta": np.asarray(g["prog_eta"]),
    }
    id_scale_sources = {
        "v": g.get("id_v", truth["v"]),
        "vdot": g.get("id_v_dot", truth["vdot"]),
        "w": g.get("id_w", truth["w"]),
        "wdot": g.get("id_w_dot", truth["wdot"]),
    }
    scales = {name: _safe_scale(values) for name, values in id_scale_sources.items()}
    return PrognosisProblem(
        case="fitzhugh_nagumo",
        trajectory=trajectory,
        truth=truth,
        state_sources={
            "v": ("state", 0),
            "vdot": ("derived", "vdot"),
            "w": ("state", 1),
            "wdot": ("derived", "wdot"),
        },
        eta_source=("derived", "eta"),
        c_mean=g["theta_mean_fhn"],
        Sigma_c=g["Sigma_theta_fhn"],
        P0_z=np.zeros((2, 2)),
        Q_z=g["Q_z_ut"],
        step_fn=g["fhn_step_ut"],
        derived_fns={
            "eta": g["f_eta_ut"],
            "vdot": g["f_vdot_ut"],
            "wdot": g["f_wdot_ut"],
        },
        scales=scales,
        eta_scale=_safe_scale(g.get("id_eta", truth["eta"])),
        max_var=g.get("_max_var"),
    )


def _allen_cahn_problem(
    case: str, g: Mapping[str, Any], unknown_eps2: bool
) -> PrognosisProblem:
    import jax.numpy as jnp

    prog_u = np.asarray(g["prog_u"], dtype=np.float64)
    prog_eta = np.asarray(g["prog_eta"], dtype=np.float64)
    mapper = g["mapper_result"]
    weights = np.asarray(mapper.active_weights, dtype=np.float64).reshape(-1)
    weight_vars = np.asarray(mapper.active_variances, dtype=np.float64).reshape(-1)
    exps_np = _monomial_exponents(mapper.active_names)
    exps = jnp.asarray(exps_np, dtype=jnp.float64)
    if unknown_eps2:
        eps2 = float(g["EPS2_learned"])
        eps2_var = float(
            np.asarray(mapper.known_Sigma, dtype=np.float64).reshape(-1)[0]
        )
        if not np.isfinite(eps2) or eps2 <= 0.0:
            raise ValueError(f"learned Allen-Cahn eps2 must be positive, got {eps2}")
        c_mean = np.concatenate([[eps2], weights])
        Sigma = np.zeros((c_mean.size, c_mean.size), dtype=np.float64)
        Sigma[0, 0] = max(eps2_var, 1e-16)
        Sigma[1:, 1:] = np.diag(np.maximum(weight_vars, 1e-16))
        coefficient_parameterization = "linear-learned-eps2"
    else:
        Sigma = np.diag(np.maximum(weight_vars, 1e-16))
        c_mean = weights
        eps2 = float(g.get("_EPS2", g.get("EPS2", 1e-4)))
        coefficient_parameterization = "linear-known-eps2"

    forcing = jnp.asarray(g["prog_f"], dtype=jnp.float64)
    forcing_np = np.asarray(g["prog_f"], dtype=np.float64)
    dt = float(g["dt"])
    x = np.asarray(g["x_vec"], dtype=np.float64)
    k_np = 2.0 * np.pi * np.fft.fftfreq(len(x), d=float(x[1] - x[0]))
    k_ang = jnp.asarray(k_np, dtype=jnp.float64)
    coefficient_offset = 1 if unknown_eps2 else 0

    def eta_fn(k: int, u: Any, theta: Any) -> Any:
        del k
        beta = theta[coefficient_offset:]
        return jnp.sum(beta[:, None] * u[None, :] ** exps[:, None], axis=0)

    def rhs(k: int, u: Any, theta: Any) -> Any:
        # Diffusivity is physically nonnegative. The learned Gaussian
        # posterior can place sigma points below zero when its variance is
        # large; projecting those points prevents an unphysical backward-heat
        # equation while retaining the reported Gaussian coefficient moments.
        eps = jnp.maximum(theta[0], 0.0) if unknown_eps2 else eps2
        uxx = jnp.real(jnp.fft.ifft(-(k_ang**2) * jnp.fft.fft(u)))
        return eps * uxx + 5.0 * u - eta_fn(k, u, theta) + forcing[:, k]

    def step_fn(k: int, u: Any, theta: Any) -> Any:
        # The paper propagates coefficient sigma points and MC particles with RK4.
        h = dt
        k1 = rhs(k, u, theta)
        k2 = rhs(k, u + 0.5 * h * k1, theta)
        k3 = rhs(k, u + 0.5 * h * k2, theta)
        k4 = rhs(min(k + 1, forcing.shape[1] - 1), u + h * k3, theta)
        return u + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0

    # Paper mean rollout: Crank--Nicolson diffusion and forward-Euler
    # reaction/forcing, exactly matching the dataset's Fourier IMEX scheme.
    trajectory = np.zeros_like(prog_u.T)
    trajectory[0] = prog_u[:, 0]
    u_hat = np.fft.fft(trajectory[0])
    linear = -eps2 * k_np**2
    denominator = 1.0 - 0.5 * dt * linear
    numerator = 1.0 + 0.5 * dt * linear
    for k in range(len(trajectory) - 1):
        u_now = np.fft.ifft(u_hat).real
        eta_now = np.sum(weights[:, None] * u_now[None, :] ** exps_np[:, None], axis=0)
        nonlinear = 5.0 * u_now - eta_now + forcing_np[:, k]
        u_hat = (numerator * u_hat + dt * np.fft.fft(nonlinear)) / denominator
        trajectory[k + 1] = np.fft.ifft(u_hat).real

    # The reported Allen--Cahn band is coefficient uncertainty only; the
    # paper does not add a separate Q_prg process covariance.
    Q_z = np.zeros((trajectory.shape[1], trajectory.shape[1]), dtype=np.float64)
    prognosis_integrator = "imex-cn-fe-mean__rk4-uq"
    return PrognosisProblem(
        case=case,
        trajectory=trajectory,
        truth={"u": prog_u.T, "eta": prog_eta.T},
        state_sources={"u": ("state_all", None)},
        eta_source=("derived", "eta"),
        c_mean=c_mean,
        Sigma_c=Sigma,
        P0_z=np.zeros((trajectory.shape[1],) * 2),
        Q_z=Q_z,
        step_fn=step_fn,
        derived_fns={"eta": eta_fn},
        scales={"u": _safe_scale(g.get("id_u", prog_u))},
        eta_scale=_safe_scale(g.get("id_eta", prog_eta)),
        rank=None,
        max_var=None,
        metadata={
            "coefficient_parameterization": coefficient_parameterization,
            "prognosis_integrator": prognosis_integrator,
        },
    )


def _burgers_problem(case: str, g: Mapping[str, Any], sparse: bool) -> PrognosisProblem:
    import jax.numpy as jnp

    prog_u = np.asarray(g["prog_u"], dtype=np.float64)
    prog_eta = np.asarray(g["prog_eta"], dtype=np.float64)
    weights, Sigma, _ = _mapper_theta(g)
    pointwise_mapper_coeff = float(weights[0])
    if bool(g.get("BURGERS_ORACLE_TRUE_COEFFICIENT_ABLATION", False)):
        raise ValueError(
            "the oracle true-coefficient ablation cannot supply reported prognosis results"
        )
    forcing = jnp.asarray(g["prog_f"], dtype=jnp.float64)
    dt = float(g["dt"])
    dx = float(g["dx"])
    flux = g["rusanov_flux_div_jax"]

    # Canonical pipelines accept theta inside the conservative numerical flux,
    # so it controls both F_theta and the Rusanov wave speed.  Keep support for
    # older one-argument namespaces used by lightweight downstream tests.
    try:
        flux_accepts_coefficient = len(inspect.signature(flux).parameters) >= 2
    except (TypeError, ValueError):
        flux_accepts_coefficient = False

    # Dense and sparse prognosis use the same recovered mapper posterior.  The
    # coefficient is passed into both the physical Rusanov flux and wave speed.
    flux_coeff = pointwise_mapper_coeff
    flux_variance = float(np.asarray(Sigma[:1, :1], dtype=np.float64)[0, 0])
    coefficient_source = str(
        g.get("MAPPER_COEFFICIENT_SOURCE", "symbolic-mapper-posterior")
    )
    mapper_refit = g.get("BURGERS_MAPPER_REFIT")
    c_mean = np.array([flux_coeff], dtype=np.float64)
    Sigma = np.array([[flux_variance]], dtype=np.float64)

    def eta_fn(k: int, u: Any, theta: Any) -> Any:
        del k
        if flux_accepts_coefficient:
            return flux(u, theta[0])
        return theta[0] * flux(u)

    def rhs(k: int, u: Any, theta: Any) -> Any:
        return -eta_fn(k, u, theta) + forcing[:, k]

    def step_fn(k: int, u: Any, theta: Any) -> Any:
        # Paper Eq. (42): conservative forward-Euler Rusanov stepping with a
        # local CFL limit, recomputed after every local step.
        current = u
        elapsed = 0.0
        tolerance = 1e-14 * max(1.0, dt)
        for _ in range(10_000):
            if dt - elapsed <= tolerance:
                break
            characteristic_speed = float(
                np.max(np.abs(float(np.asarray(theta[0])) * np.asarray(current)))
            )
            cfl_step = 0.45 * dx / max(characteristic_speed, 1e-12)
            h = min(dt - elapsed, cfl_step)
            # Match datasets/simulation/inviscid_burgers.py: the known source
            # is sampled at the output time and held fixed over this interval.
            local_rhs = -eta_fn(k, current, theta) + forcing[:, k]
            current = current + h * local_rhs
            elapsed += h
        else:
            raise RuntimeError("Burgers adaptive CFL sub-stepping did not converge")
        return current

    trajectory = np.zeros_like(prog_u.T)
    trajectory[0] = prog_u[:, 0]
    for k in range(len(trajectory) - 1):
        trajectory[k + 1] = np.asarray(step_fn(k, trajectory[k], c_mean))
    Q_z = _learned_spatial_q(g)
    ux_fn = lambda k, u, theta: (jnp.roll(u, -1) - jnp.roll(u, 1)) / (2.0 * dx)
    ut_fn = lambda k, u, theta: rhs(k, u, theta)
    truth = {"u": prog_u.T, "eta": prog_eta.T}
    # u is the prognosed Burgers state. u_x is a derived, shock-sensitive
    # diagnostic and must not be averaged into the headline state metrics.
    sources: dict[str, Source] = {"u": ("state_all", None)}
    diagnostics: dict[str, Source] = {}
    derived = {"eta": eta_fn, "ux": ux_fn, "ut": ut_fn}
    if "prog_ux" in g:
        truth["ux"] = np.asarray(g["prog_ux"], dtype=np.float64).T
        diagnostics["ux"] = ("derived", "ux")
    return PrognosisProblem(
        case=case,
        trajectory=trajectory,
        truth=truth,
        state_sources=sources,
        diagnostic_sources=diagnostics,
        eta_source=("derived", "eta"),
        c_mean=c_mean,
        Sigma_c=Sigma,
        P0_z=np.zeros((trajectory.shape[1],) * 2),
        Q_z=Q_z,
        step_fn=step_fn,
        derived_fns=derived,
        scales={
            name: _safe_scale(g.get("id_u" if name == "u" else "id_ux", truth[name]))
            for name in (*sources, *diagnostics)
        },
        eta_scale=_safe_scale(g.get("id_eta", prog_eta)),
        rank=None,
        max_var=4.0 * float(np.var(trajectory)),
        metadata={
            "recovered_flux_coefficient": flux_coeff,
            "pointwise_mapper_coefficient": pointwise_mapper_coeff,
            "flux_coefficient_source": coefficient_source,
            "prognosis_integrator": "rusanov-adaptive-cfl045-euler",
            "cfl_number": 0.45,
            "forcing_evaluation": "left-endpoint-held-per-output-interval",
            "field_anchor_realization": "direct-conservative-mean-trajectory",
            "identification_posterior_samples": int(
                g.get("IDENTIFICATION_POSTERIOR_SAMPLES", 0)
            ),
            "mapper_coefficient_variance": flux_variance,
            **(
                {}
                if mapper_refit is None
                else {
                    "mapper_refit_smooth_threshold": float(
                        mapper_refit.smooth_threshold
                    ),
                    "mapper_refit_n_selected": int(mapper_refit.n_selected),
                    "mapper_refit_selected_fraction": float(
                        mapper_refit.selected_fraction
                    ),
                    "mapper_refit_weighted_residual_scale": float(
                        mapper_refit.weighted_residual_scale
                    ),
                }
            ),
        },
    )


def problem_from_pipeline_namespace(
    case: str, g: Mapping[str, Any]
) -> PrognosisProblem:
    if case == "dupont_known_mu":
        return _dupont_problem(case, g, False)
    if case == "dupont_unknown_mu":
        return _dupont_problem(case, g, True)
    if case == "fitzhugh_nagumo":
        return _fhn_problem(g)
    if case.startswith("allen_cahn"):
        return _allen_cahn_problem(case, g, "unknown" in case)
    if case.startswith("burgers"):
        return _burgers_problem(case, g, case.endswith("sparse"))
    raise KeyError(case)


def benchmark_pipeline_namespace(
    case: str,
    seed: int,
    namespace: Mapping[str, Any],
    output_path: str | Path,
    n_particles: int = 500,
    batch_size: int = 100,
    quiet: bool = False,
) -> list[dict[str, Any]]:
    problem = problem_from_pipeline_namespace(case, namespace)
    rows = evaluate_problem(problem, seed, n_particles, batch_size, quiet)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2, default=float))
    return rows


@contextmanager
def _defer_pipeline_plots():
    """Discard source-pipeline figures; the paired sweep plots once at the end."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    original_show = plt.show
    original_pyplot_savefig = plt.savefig
    original_figure_savefig = Figure.savefig
    plt.show = lambda *args, **kwargs: plt.close("all")
    plt.savefig = lambda *args, **kwargs: None
    Figure.savefig = lambda *args, **kwargs: None
    try:
        yield
    finally:
        plt.show = original_show
        plt.savefig = original_pyplot_savefig
        Figure.savefig = original_figure_savefig
        plt.close("all")


def execute_case_seed(
    case: str,
    seed: int,
    output_path: Path,
    n_particles: int,
    batch_size: int,
    quiet: bool,
) -> list[dict[str, Any]]:
    import random
    import runpy

    pipeline = CASE_PIPELINES[case]
    if not pipeline.exists():
        raise FileNotFoundError(f"missing raw Python case pipeline: {pipeline}")
    stage_bar = tqdm(
        total=3,
        desc=f"{case}/seed{seed}: Python stages",
        leave=False,
        disable=quiet,
        position=2,
    )
    started = time.perf_counter()
    previous_seed = os.environ.get("CODYNA_PROGNOSIS_SEED")
    previous_plot_dir = os.environ.get("CODYNA_PROGNOSIS_PLOT_DIR")
    os.environ["CODYNA_PROGNOSIS_SEED"] = str(seed)
    os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = str(
        output_path.parent.parent / "plots" / case / f"seed{seed}"
    )
    random.seed(seed)
    np.random.seed(seed)
    try:
        stage_bar.set_postfix_str("identification + mapping")
        with _defer_pipeline_plots():
            namespace = runpy.run_path(
                str(pipeline),
                init_globals={"seed": seed},
                run_name=f"__codyna_{case}_seed{seed}__",
            )
        identification = _identification_metrics(case, namespace)
        spatial_uncertainty = _spatial_uncertainty(case, namespace)
        stage_bar.update(1)
        stage_bar.set_postfix_str("build shared prognosis problem")
        problem = problem_from_pipeline_namespace(case, namespace)
        stage_bar.update(1)
        stage_bar.set_postfix_str("paired DPLR-UT + particle MC")
        figure_artifact = None
        identification_fields = None
        figure_axes = None
        # Figures 6--9 use the declared representative seed 0.  Persisting
        # every particle/field result for all five seeds is unnecessary.
        if int(seed) == 0 and case in (
            "allen_cahn_unknown_eps2_sparse",
            "burgers_sparse",
        ):
            from corrected_pde_figures import identification_figure_fields

            artifact_root = output_path.parent.parent
            figure_artifact = (
                artifact_root
                / "field_artifacts"
                / "checkpoints"
                / f"{case}__seed{seed}.npz"
            )
            identification_fields = identification_figure_fields(case, namespace)
            figure_axes = (namespace["x_vec"], namespace["t_vec"])
        rows = evaluate_problem(
            problem,
            seed,
            n_particles,
            batch_size,
            quiet,
            figure_artifact_path=figure_artifact,
            identification_figure_fields=identification_fields,
            figure_axes=figure_axes,
        )
        stage_bar.update(1)
    finally:
        stage_bar.close()
        if previous_seed is None:
            os.environ.pop("CODYNA_PROGNOSIS_SEED", None)
        else:
            os.environ["CODYNA_PROGNOSIS_SEED"] = previous_seed
        if previous_plot_dir is None:
            os.environ.pop("CODYNA_PROGNOSIS_PLOT_DIR", None)
        else:
            os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = previous_plot_dir
    fit_seconds = (
        time.perf_counter() - started - sum(float(r["rollout_seconds"]) for r in rows)
    )
    provenance = {
        "experiment_schema_version": EXPERIMENT_SCHEMA_VERSION,
        "mc_schema_version": MC_SCHEMA_VERSION,
        "pipeline_sha256": _pipeline_sha256(case),
        "implementation_sha256": _implementation_sha256(),
        "prognosis_input_fingerprint": _problem_input_fingerprint(
            problem, seed=seed, n_particles=n_particles, batch_size=batch_size
        ),
        "mc_batch_size": int(batch_size),
    }
    for row in rows:
        row["fit_seconds"] = max(fit_seconds, 0.0)
        row.update(identification)
        row.update(provenance)
        row["spatial_uncertainty_applicable"] = bool(spatial_uncertainty["applicable"])
        if spatial_uncertainty.get("applicable"):
            row["kernel_length_scale"] = spatial_uncertainty["kernel_length_scale"]
            row["gamma2"] = spatial_uncertainty["gamma2"]
            for key in (
                "spatial_operator",
                "fourier_modes",
                "fourier_regularization",
                "fourier_gcv",
                "fourier_effective_df",
            ):
                if key in spatial_uncertainty:
                    row[key] = spatial_uncertainty[key]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, indent=2))
    artifact_root = output_path.parent.parent
    id_dir = artifact_root / "identification" / "checkpoints"
    uq_dir = artifact_root / "spatial_uncertainty" / "checkpoints"
    id_dir.mkdir(parents=True, exist_ok=True)
    uq_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{case}__seed{seed}.json"
    (id_dir / stem).write_text(
        json.dumps(
            {
                "schema_version": EXPERIMENT_SCHEMA_VERSION,
                "case": case,
                "seed": seed,
                "pipeline_sha256": provenance["pipeline_sha256"],
                "implementation_sha256": provenance["implementation_sha256"],
                **identification,
            },
            indent=2,
        )
    )
    (uq_dir / stem).write_text(
        json.dumps(
            {
                "case": case,
                "seed": seed,
                "pipeline_sha256": provenance["pipeline_sha256"],
                "implementation_sha256": provenance["implementation_sha256"],
                **spatial_uncertainty,
            },
            indent=2,
        )
    )
    if figure_artifact is not None and int(seed) == 0:
        from corrected_pde_figures import plot_figure_artifact

        plot_figure_artifact(figure_artifact, artifact_root / "paper_figures")
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _flatten_mapping(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}_{key}" if prefix else str(key)
        if isinstance(item, Mapping):
            out.update(_flatten_mapping(item, name))
        else:
            out[name] = item
    return out


def _summary_rows(
    rows: list[dict[str, Any]], quiet: bool = False
) -> list[dict[str, Any]]:
    core_metrics = (
        "state_nrmse",
        "eta_nrmse",
        "state_crps",
        "eta_crps",
        "fit_seconds",
        "rollout_seconds",
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["case"], row["method"]), []).append(row)
    out = []
    progress = tqdm(
        groups.items(),
        desc="Aggregate case/method summaries",
        leave=False,
        disable=quiet,
    )
    for (case, method), group in progress:
        summary = {
            "case": case,
            "setting": CASE_LABELS[case],
            "method": method,
            "n_seeds": len(group),
        }
        diagnostic_metrics = sorted(
            key
            for key in set.intersection(*(set(row) for row in group))
            if key not in core_metrics
            and (key.endswith("_nrmse") or key.endswith("_crps"))
        )
        metrics = (*core_metrics, *diagnostic_metrics)
        for metric in metrics:
            values = np.asarray([float(r[metric]) for r in group], dtype=np.float64)
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        out.append(summary)
    return out


def _write_latex(path: Path, summary: list[dict[str, Any]]) -> None:
    def fmt(row: Mapping[str, Any], metric: str) -> str:
        return f"{row[metric + '_mean']:.4g} $\\pm$ {row[metric + '_std']:.3g}"

    lines = [
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Setting & Method & $\eta$ NRMSE & State NRMSE & State CRPS & $\eta$ CRPS & Rollout (s) \\",
        r"\midrule",
    ]
    for row in summary:
        label = (
            str(row["setting"]).replace("—", "--").replace("eps2", r"$\varepsilon^2$")
        )
        lines.append(
            f"{label} & {row['method']} & {fmt(row, 'eta_nrmse')} & {fmt(row, 'state_nrmse')} & "
            f"{fmt(row, 'state_crps')} & {fmt(row, 'eta_crps')} & {fmt(row, 'rollout_seconds')} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n")


def _print_case_summary(summary: list[dict[str, Any]], case: str) -> None:
    """Print the two paired method rows once a case's requested seeds finish."""
    case_rows = [row for row in summary if row["case"] == case]
    if not case_rows:
        return

    def value(row: Mapping[str, Any], metric: str) -> str:
        mean = float(row[f"{metric}_mean"])
        std = float(row[f"{metric}_std"])
        return f"{mean:.5g} +/- {std:.3g}"

    headers = ("Method", "Seeds", "State NRMSE", "eta NRMSE", "State CRPS", "eta CRPS")
    body = [
        (
            str(row["method"]),
            str(row["n_seeds"]),
            value(row, "state_nrmse"),
            value(row, "eta_nrmse"),
            value(row, "state_crps"),
            value(row, "eta_crps"),
        )
        for row in case_rows
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in body))
        for i in range(len(headers))
    ]
    tqdm.write(f"\n{CASE_LABELS[case]} — paired prognosis summary")
    tqdm.write("  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))))
    tqdm.write("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in body:
        tqdm.write("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))


def _print_seed_rows(rows: list[dict[str, Any]]) -> None:
    """Show the paired result as soon as both propagators finish for one seed."""
    if not rows:
        return
    tqdm.write(f"\n{rows[0]['setting']} — seed {rows[0]['seed']} paired result")
    tqdm.write(
        f"{'Method':<29} {'State NRMSE':>12} {'eta NRMSE':>12} {'State CRPS':>12} {'eta CRPS':>12}"
    )
    tqdm.write(f"{'-' * 29} {'-' * 12} {'-' * 12} {'-' * 12} {'-' * 12}")
    for row in rows:
        tqdm.write(
            f"{str(row['method']):<29} {float(row['state_nrmse']):>12.5g} "
            f"{float(row['eta_nrmse']):>12.5g} {float(row['state_crps']):>12.5g} "
            f"{float(row['eta_crps']):>12.5g}"
        )
    diagnostic_names = [
        name for name in str(rows[0].get("diagnostic_names", "")).split(",") if name
    ]
    for name in diagnostic_names:
        tqdm.write(f"  Diagnostic {name} NRMSE: {float(rows[0][name + '_nrmse']):.5g}")
        for row in rows:
            tqdm.write(
                f"    {row['method']}: {name} CRPS={float(row[name + '_crps']):.5g}"
            )


def _write_summary_plots(
    results_dir: Path,
    summary: list[dict[str, Any]],
    quiet: bool = False,
) -> list[Path]:
    """Write method-comparison figures after the paired sweep has completed."""
    if not summary:
        return []
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    plot_dir = results_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    metrics = (
        ("state_crps", "State CRPS", "state_crps_comparison"),
        ("eta_crps", r"$\eta$ CRPS", "eta_crps_comparison"),
        ("rollout_seconds", "Rollout time (s)", "rollout_time_comparison"),
    )
    methods = list(dict.fromkeys(str(row["method"]) for row in summary))
    cases = [
        case for case in PAPER_CASES if any(row["case"] == case for row in summary)
    ]
    lookup = {(row["case"], row["method"]): row for row in summary}
    x = np.arange(len(cases), dtype=float)
    width = 0.8 / max(len(methods), 1)
    colors = ("#3366AA", "#DD7E00", "#449944", "#AA4499")
    written: list[Path] = []
    progress = tqdm(
        metrics, desc="Write final paired plots", leave=False, disable=quiet
    )
    for metric, ylabel, stem in progress:
        fig, ax = plt.subplots(figsize=(max(9.0, 1.5 * len(cases)), 5.2))
        for method_index, method in enumerate(methods):
            means = [float(lookup[(case, method)][f"{metric}_mean"]) for case in cases]
            stds = [float(lookup[(case, method)][f"{metric}_std"]) for case in cases]
            offset = (method_index - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                means,
                width=width,
                yerr=stds,
                capsize=3,
                label=method,
                color=colors[method_index % len(colors)],
                alpha=0.9,
            )
        ax.set_ylabel(ylabel)
        ax.set_xticks(x, [CASE_LABELS[case] for case in cases], rotation=28, ha="right")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 300})):
            path = plot_dir / f"{stem}.{suffix}"
            fig.savefig(path, bbox_inches="tight", **kwargs)
            written.append(path)
        plt.close(fig)
    return written


def collect_results(
    results_dir: Path,
    quiet: bool = False,
    make_plots: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    files = sorted((results_dir / "checkpoints").glob("*.json"))
    rows = []
    for path in tqdm(files, desc="Load seed checkpoints", leave=False, disable=quiet):
        checkpoint_rows = json.loads(path.read_text())
        if checkpoint_rows:
            case = str(checkpoint_rows[0].get("case", ""))
            particles = int(checkpoint_rows[0].get("n_particles", -1))
            if case in PAPER_CASES and not _checkpoint_is_compatible(
                case, path, particles
            ):
                continue
        rows.extend(checkpoint_rows)
    rows.sort(key=lambda r: (PAPER_CASES.index(r["case"]), int(r["seed"]), r["method"]))
    summary = _summary_rows(rows, quiet=quiet) if rows else []
    _write_csv(results_dir / "prognosis_dplr_vs_mc_per_seed.csv", rows)
    _write_csv(results_dir / "prognosis_dplr_vs_mc_summary.csv", summary)
    _write_latex(results_dir / "prognosis_dplr_vs_mc_table.tex", summary)
    identification_rows = []
    for row in rows:
        if row["method"] != "CoDyna DPLR-UT" or "id_common_state_nrmse" not in row:
            continue
        identification_rows.append(
            {
                key: value
                for key, value in row.items()
                if key in ("case", "setting", "seed")
                or key.startswith("id_")
                or key in ("eps2_hat", "eps2_std")
                or key.startswith("mapper_")
            }
        )
    _write_csv(results_dir / "identification_codyna_per_seed.csv", identification_rows)
    identification_summary = []
    for case in dict.fromkeys(str(row["case"]) for row in identification_rows):
        group = [row for row in identification_rows if row["case"] == case]
        item: dict[str, Any] = {
            "case": case,
            "setting": CASE_LABELS[case],
            "n_seeds": len(group),
        }
        numeric = sorted(
            set.intersection(*(set(row) for row in group))
            - {"case", "setting", "seed", "id_state_names"}
        )
        for key in numeric:
            values = np.asarray([float(row[key]) for row in group])
            item[f"{key}_mean"] = float(np.mean(values))
            item[f"{key}_std"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        identification_summary.append(item)
    _write_csv(
        results_dir / "identification_codyna_summary.csv", identification_summary
    )
    uncertainty_rows = []
    for path in sorted(
        (results_dir / "spatial_uncertainty" / "checkpoints").glob("*.json")
    ):
        uncertainty_rows.append(_flatten_mapping(json.loads(path.read_text())))
    _write_csv(results_dir / "spatial_uncertainty_per_seed.csv", uncertainty_rows)
    uncertainty_summary = []
    for case in dict.fromkeys(str(row["case"]) for row in uncertainty_rows):
        group = [row for row in uncertainty_rows if row["case"] == case]
        item: dict[str, Any] = {
            "case": case,
            "setting": CASE_LABELS[case],
            "n_seeds": len(group),
            "applicable": bool(group[0]["applicable"]),
        }
        if item["applicable"]:
            common = set.intersection(*(set(row) for row in group)) - {
                "case",
                "seed",
                "applicable",
                "covariance_source",
                "schema_version",
                "pipeline_sha256",
                "implementation_sha256",
            }
            for key in sorted(common):
                if isinstance(group[0][key], (int, float)):
                    values = np.asarray([float(row[key]) for row in group])
                    item[f"{key}_mean"] = float(np.mean(values))
                    item[f"{key}_std"] = (
                        float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    )
        else:
            item["reason"] = group[0].get("reason", "not applicable")
        uncertainty_summary.append(item)
    _write_csv(results_dir / "spatial_uncertainty_summary.csv", uncertainty_summary)
    if make_plots:
        _write_summary_plots(results_dir, summary, quiet=quiet)
    return rows, summary


def _checkpoint_is_compatible(
    case: str,
    path: Path,
    n_particles: int,
    batch_size: int | None = None,
) -> bool:
    """Reject checkpoints produced by a different uncertainty experiment."""
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if len(rows) != 2 or any(
        int(row.get("n_particles", -1)) != int(n_particles) for row in rows
    ):
        return False
    if case in CORRECTED_PDE_CASES:
        if {row.get("method") for row in rows} != {
            "CoDyna DPLR-UT",
            f"CoDyna Particle MC ({n_particles})",
        }:
            return False
        expected_pipeline = _pipeline_sha256(case)
        expected_implementation = _implementation_sha256()
        fingerprint_pattern = re.compile(r"[0-9a-f]{64}")
        if any(
            int(row.get("experiment_schema_version", -1)) != EXPERIMENT_SCHEMA_VERSION
            or int(row.get("mc_schema_version", -1)) != MC_SCHEMA_VERSION
            or row.get("pipeline_sha256") != expected_pipeline
            or row.get("implementation_sha256") != expected_implementation
            or fingerprint_pattern.fullmatch(
                str(row.get("prognosis_input_fingerprint", ""))
            )
            is None
            or (
                batch_size is not None
                and int(row.get("mc_batch_size", -1)) != int(batch_size)
            )
            for row in rows
        ):
            return False
        if len({row["prognosis_input_fingerprint"] for row in rows}) != 1:
            return False
    if any(row.get("nrmse_definition") != "l2-norm-ratio" for row in rows):
        return False
    if case.startswith("allen_cahn"):
        expected = "linear-learned-eps2" if "unknown" in case else "linear-known-eps2"
        return all(
            "variance_cap" in row
            and row["variance_cap"] is None
            and row.get("coefficient_parameterization") == expected
            and row.get("prognosis_integrator") == "imex-cn-fe-mean__rk4-uq"
            for row in rows
        )
    if case.startswith("burgers"):
        expected_source = "smooth-region-stitched-posterior-refit"
        return all(
            row.get("state_names") == "u"
            and row.get("diagnostic_names") == "ux"
            and np.isfinite(float(row.get("recovered_flux_coefficient", np.nan)))
            and np.isfinite(float(row.get("pointwise_mapper_coefficient", np.nan)))
            and row.get("flux_coefficient_source") == expected_source
            and np.isfinite(float(row.get("mapper_coefficient_variance", np.nan)))
            and np.isclose(float(row.get("mapper_refit_smooth_threshold", np.nan)), 0.1)
            and int(row.get("mapper_refit_n_selected", 0)) > 1
            and 0.0 < float(row.get("mapper_refit_selected_fraction", 0.0)) <= 1.0
            and row.get("prognosis_integrator") == "rusanov-adaptive-cfl045-euler"
            and row.get("forcing_evaluation")
            == "left-endpoint-held-per-output-interval"
            and int(row.get("identification_posterior_samples", 0)) == 120
            and "conservative_flux_coefficient" not in row
            and "ux_nrmse" in row
            and "ux_crps" in row
            for row in rows
        )
    return True


def run_suite(
    cases: Iterable[str] = PAPER_CASES,
    seeds: Iterable[int] = range(5),
    n_particles: int = 500,
    batch_size: int = 100,
    results_dir: str | Path = HERE / "results",
    resume: bool = True,
    quiet: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases, seeds = list(cases), list(seeds)
    unknown = sorted(set(cases) - set(PAPER_CASES))
    if unknown:
        raise ValueError(f"unknown cases: {unknown}")
    results_dir = Path(results_dir)
    checkpoints = results_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    case_bar = tqdm(cases, desc="Paper prognosis cases", disable=quiet, position=0)
    for case in case_bar:
        case_bar.set_postfix_str(CASE_LABELS[case])
        seed_bar = tqdm(
            seeds,
            desc=f"{case}: five shared fits",
            leave=False,
            disable=quiet,
            position=1,
        )
        for seed in seed_bar:
            checkpoint = checkpoints / f"{case}__seed{seed}.json"
            artifact_stem = f"{case}__seed{seed}.json"
            id_artifact = results_dir / "identification" / "checkpoints" / artifact_stem
            uq_artifact = (
                results_dir / "spatial_uncertainty" / "checkpoints" / artifact_stem
            )
            required_artifacts_exist = id_artifact.exists() and uq_artifact.exists()
            if int(seed) == 0 and case in (
                "allen_cahn_unknown_eps2_sparse",
                "burgers_sparse",
            ):
                field_artifact = (
                    results_dir
                    / "field_artifacts"
                    / "checkpoints"
                    / f"{case}__seed{seed}.npz"
                )
                required_artifacts_exist = (
                    required_artifacts_exist and field_artifact.exists()
                )
            if required_artifacts_exist and case.startswith(("allen_cahn", "burgers")):
                try:
                    id_payload = json.loads(id_artifact.read_text())
                    uq_payload = json.loads(uq_artifact.read_text())
                    expected_pipeline = _pipeline_sha256(case)
                    expected_implementation = _implementation_sha256()
                    required_artifacts_exist = (
                        int(id_payload.get("schema_version", 0))
                        == EXPERIMENT_SCHEMA_VERSION
                        and int(uq_payload.get("schema_version", 0))
                        == SPATIAL_UNCERTAINTY_SCHEMA_VERSION
                        and id_payload.get("pipeline_sha256") == expected_pipeline
                        and uq_payload.get("pipeline_sha256") == expected_pipeline
                        and id_payload.get("implementation_sha256")
                        == expected_implementation
                        and uq_payload.get("implementation_sha256")
                        == expected_implementation
                    )
                except (OSError, ValueError, json.JSONDecodeError):
                    required_artifacts_exist = False
            if not case.startswith(("allen_cahn", "burgers")):
                required_artifacts_exist = True
            if (
                resume
                and checkpoint.exists()
                and required_artifacts_exist
                and _checkpoint_is_compatible(case, checkpoint, n_particles, batch_size)
            ):
                seed_bar.set_postfix(seed=seed, status="resumed")
                _print_seed_rows(json.loads(checkpoint.read_text()))
                continue
            if resume and checkpoint.exists():
                seed_bar.set_postfix(seed=seed, status="stale config; recomputing")
            seed_bar.set_postfix(seed=seed, status="fit+paired UQ")
            paired_rows = execute_case_seed(
                case, int(seed), checkpoint, n_particles, batch_size, quiet
            )
            _print_seed_rows(paired_rows)
            collect_results(results_dir, quiet=True)
        _, current_summary = collect_results(results_dir, quiet=True)
        _print_case_summary(current_summary, case)
    # Plot only after all selected DPLR-UT/Monte-Carlo pairs are complete.
    case_bar.close()
    from corrected_pde_figures import FIGURE_CASES, plot_figure_artifact

    for case in cases:
        if case not in FIGURE_CASES:
            continue
        available = sorted(
            (results_dir / "field_artifacts" / "checkpoints").glob(f"{case}__seed*.npz")
        )
        if available:
            plot_figure_artifact(available[0], results_dir / "paper_figures")
    rows, final_summary = collect_results(results_dir, quiet=quiet, make_plots=True)
    tqdm.write("\nFinal paired prognosis tables")
    for case in cases:
        _print_case_summary(final_summary, case)
    return rows, final_summary


def run_case(case: str, **kwargs: Any):
    return run_suite(cases=[case], **kwargs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=PAPER_CASES,
        action="append",
        help="Repeat to select cases; default is all seven.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-particles", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print selected raw-Python tasks without fitting.",
    )
    args = parser.parse_args(argv)
    if args.list_cases:
        for case in PAPER_CASES:
            print(f"{case:40s} {CASE_LABELS[case]}")
        return 0
    if args.dry_run:
        for case in args.case or PAPER_CASES:
            pipeline = CASE_PIPELINES[case]
            for seed in args.seeds:
                print(f"{case} seed={seed} pipeline={pipeline.relative_to(REPO_DIR)}")
        return 0
    run_suite(
        cases=args.case or PAPER_CASES,
        seeds=args.seeds,
        n_particles=args.n_particles,
        batch_size=args.batch_size,
        results_dir=args.results_dir,
        resume=not args.no_resume,
        quiet=args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
