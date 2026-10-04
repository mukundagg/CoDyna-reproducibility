"""Training-only selection of a regularised periodic Fourier derivative."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PeriodicDerivativeFit:
    operator: np.ndarray
    left_factor: np.ndarray
    right_factor: np.ndarray
    variance: np.ndarray
    modes: int
    regularization: float
    gcv: float
    effective_df: float


def _basis(x: np.ndarray, modes: int, period: float):
    phase = 2.0 * np.pi * (x - x.min()) / period
    design = [np.ones_like(x)]
    derivative = [np.zeros_like(x)]
    penalty = [0.0]
    for mode in range(1, modes + 1):
        omega = 2.0 * np.pi * mode / period
        design.extend((np.cos(mode * phase), np.sin(mode * phase)))
        derivative.extend(
            (-(omega**2) * np.cos(mode * phase), -(omega**2) * np.sin(mode * phase))
        )
        penalty.extend((float(mode**4), float(mode**4)))
    return np.column_stack(design), np.column_stack(derivative), np.asarray(penalty)


def fit_periodic_second_derivative(
    x: np.ndarray,
    training_fields: np.ndarray,
    *,
    period: float,
    mode_candidates=(6, 8, 10, 12, 16, 20, 24, 32, 40, 48),
    regularization_candidates=None,
) -> PeriodicDerivativeFit:
    """Select a linear second-derivative operator by GCV on training data only."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(training_fields, dtype=np.float64)
    if y.ndim != 2 or y.shape[0] != x.size:
        raise ValueError("training_fields must have shape (n_sites, n_times)")
    if regularization_candidates is None:
        regularization_candidates = np.logspace(-8, 3, 48)

    scale = max(float(np.mean(y * y)), 1e-15)
    best = None
    for modes in mode_candidates:
        if 1 + 2 * modes > x.size:
            continue
        design, dxx, penalty = _basis(x, int(modes), float(period))
        if not (np.all(np.isfinite(design)) and np.all(np.isfinite(dxx))):
            continue
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            gram = design.T @ design
        if not np.all(np.isfinite(gram)):
            continue
        for regularization in regularization_candidates:
            normal = gram + float(regularization) * np.diag(penalty)
            try:
                solve_design = np.linalg.solve(normal, design.T)
            except np.linalg.LinAlgError:
                continue
            if not np.all(np.isfinite(solve_design)):
                continue
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                smoother = design @ solve_design
                residual = y - smoother @ y
            if not (np.all(np.isfinite(smoother)) and np.all(np.isfinite(residual))):
                continue
            effective_df = float(np.trace(smoother))
            denominator = max(1.0 - effective_df / x.size, 1e-8)
            score = float(np.mean(residual * residual) / (denominator**2 * scale))
            if best is None or score < best[0]:
                best = (
                    score,
                    int(modes),
                    float(regularization),
                    design,
                    dxx,
                    solve_design,
                    residual,
                    effective_df,
                )
    if best is None:
        raise RuntimeError("No valid periodic Fourier derivative candidate")

    score, modes, regularization, design, dxx, solve_design, residual, effective_df = (
        best
    )
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        operator = dxx @ solve_design
    residual_dof = max((x.size - effective_df) * y.shape[1], 1.0)
    residual_variance = float(np.sum(residual * residual) / residual_dof)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        coefficient_covariance = residual_variance * solve_design @ solve_design.T
    if not (
        np.all(np.isfinite(operator)) and np.all(np.isfinite(coefficient_covariance))
    ):
        raise RuntimeError("Selected periodic derivative operator is non-finite")
    derivative_variance = np.maximum(
        np.einsum("ij,jk,ik->i", dxx, coefficient_covariance, dxx), 0.0
    )
    return PeriodicDerivativeFit(
        operator=operator,
        left_factor=dxx,
        right_factor=solve_design,
        variance=derivative_variance,
        modes=modes,
        regularization=regularization,
        gcv=score,
        effective_df=effective_df,
    )
