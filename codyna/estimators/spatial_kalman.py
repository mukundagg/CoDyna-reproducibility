"""
SpatialKalmanFilterSmoother
============================
Kalman filter / RTS smoother for N_x spatial partitions that share the same
GP hyperparameters (A, Qd, H, R) but are coupled at each update step via a
user-supplied *spatial* injection function.

Unlike SquareRootKalmanFilterSmoother — which vmaps an independent scan over
each partition so the injection only ever sees one partition's state — this
class runs the time-scan at the *outer* level and vmaps predict/update inside:

    scan(t)  →  vmap_predict(N_x)  →  spatial_injection(all N_x states)
                                    →  vmap_update(N_x)

At each time step the injection function receives
    x_pred_all : (N_x, state_dim, 1)   — ALL partitions' predicted states
    y_all_t    : (N_x, obs_dim)         — ALL observations at this step
    t          : scalar

and returns
    y_modified : (N_x, obs_dim)
    R_eff      : (obs_dim, obs_dim)  OR  (N_x, obs_dim, obs_dim)

This makes spatial finite differences / spectral operations on u trivially
available inside the injection without any architectural workaround.
"""

import inspect as _inspect
import os
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")

import jax
import jax.numpy as jnp

from codyna.estimators.square_root_kalman import _chol_psd, _sym


def fit_squared_exponential_length_scale(
    coordinates: np.ndarray,
    training_fields: np.ndarray,
    *,
    periodic_length: float | None = None,
    max_lags: int = 32,
) -> float:
    """Fit one frozen SE length scale from identification fields only."""
    from scipy.optimize import minimize_scalar

    x = np.asarray(coordinates, dtype=np.float64).reshape(-1)
    fields = np.asarray(training_fields, dtype=np.float64)
    if fields.shape[0] != x.size:
        raise ValueError("training_fields first axis must match coordinates")
    fields = fields.reshape((x.size, -1))
    centered = fields - np.mean(fields, axis=0, keepdims=True)
    variance = float(np.mean(centered**2))
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("training fields must have positive finite spatial variance")
    order = np.argsort(x)
    x_sorted, centered = x[order], centered[order]
    distances, correlations = [], []
    for lag in range(1, min(max_lags, max(1, x.size // 4)) + 1):
        empirical = float(
            np.mean(centered * np.roll(centered, -lag, axis=0)) / variance
        )
        distance = float(np.median(np.abs(np.roll(x_sorted, -lag) - x_sorted)))
        if periodic_length is not None:
            distance = min(distance, abs(float(periodic_length) - distance))
        if np.isfinite(empirical) and distance > 0.0:
            distances.append(distance)
            correlations.append(empirical)
    distances = np.asarray(distances)
    correlations = np.asarray(correlations)
    spacing = float(np.median(np.diff(x_sorted)))
    upper = float(periodic_length / 2.0) if periodic_length else float(np.ptp(x_sorted))
    lower = max(spacing / 4.0, np.finfo(float).eps)
    result = minimize_scalar(
        lambda log_length: float(
            np.mean(
                (np.exp(-0.5 * (distances / np.exp(log_length)) ** 2) - correlations)
                ** 2
            )
        ),
        bounds=(np.log(lower), np.log(max(upper, lower * 1.01))),
        method="bounded",
    )
    if not result.success or not np.isfinite(result.x):
        raise RuntimeError("failed to fit squared-exponential length scale")
    return float(np.exp(result.x))


def fit_physics_variance_scale(
    residual: np.ndarray,
    operator_error: np.ndarray,
    stitched_variance: np.ndarray,
    base_variance: float | np.ndarray,
) -> float:
    """Fit gamma^2 by scalar physics-row residual quasi-likelihood."""
    from scipy.optimize import minimize_scalar

    residual = np.asarray(residual, dtype=np.float64)
    error = np.broadcast_to(
        np.asarray(operator_error, dtype=np.float64), residual.shape
    )
    stitched = np.broadcast_to(
        np.asarray(stitched_variance, dtype=np.float64), residual.shape
    )
    base = np.broadcast_to(np.asarray(base_variance, dtype=np.float64), residual.shape)
    valid = (
        np.isfinite(residual)
        & np.isfinite(error)
        & np.isfinite(stitched)
        & (error >= 0.0)
    )
    if not np.any(valid):
        raise ValueError("no finite physics residuals are available to fit gamma^2")
    residual, error, fixed = residual[valid], error[valid], (base + stitched)[valid]

    def objective(log_gamma2):
        variance = np.maximum(fixed + np.exp(log_gamma2) * error, np.finfo(float).tiny)
        return float(0.5 * np.sum(np.log(variance) + residual**2 / variance))

    result = minimize_scalar(objective, bounds=(-30.0, 30.0), method="bounded")
    if not result.success:
        raise RuntimeError("failed to fit gamma^2")
    return float(np.exp(result.x))


def uncertainty_contribution_summary(values: np.ndarray) -> dict[str, float]:
    """Artifact-ready min/median/mean/max summary for an uncertainty term."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("uncertainty contribution has no finite values")
    return {
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "mean": float(np.mean(finite)),
        "max": float(np.max(finite)),
    }


def fixed_stencil_operator_error(
    stencil_weights: jnp.ndarray,
    K_local: jnp.ndarray,
    k_u_operator: jnp.ndarray,
    k_operator_operator: jnp.ndarray,
) -> jnp.ndarray:
    """Return the GP mean-square error of fixed linear operator stencils."""
    ell = jnp.asarray(stencil_weights)
    K = jnp.asarray(K_local)
    cross = jnp.asarray(k_u_operator)
    exact = jnp.asarray(k_operator_operator)
    quadratic = jnp.einsum("...i,...ij,...j->...", ell, K, ell)
    error = exact - 2.0 * jnp.einsum("...i,...i->...", ell, cross) + quadratic
    tolerance = (
        64.0
        * jnp.finfo(error.dtype).eps
        * jnp.maximum(1.0, jnp.abs(exact) + jnp.abs(quadratic))
    )
    return jnp.where((error < 0.0) & (error >= -tolerance), 0.0, error)


def squared_exponential_stencil_error(
    stencil_weights: jnp.ndarray,
    local_offsets: jnp.ndarray,
    length_scale: float | jnp.ndarray,
    derivative_order: int,
    variance: float | jnp.ndarray = 1.0,
) -> jnp.ndarray:
    """GP stencil error for first/second derivatives of an SE kernel."""
    if derivative_order not in (1, 2):
        raise ValueError("derivative_order must be 1 or 2")
    offsets = jnp.asarray(local_offsets)
    length_scale = jnp.asarray(length_scale, dtype=offsets.dtype)
    variance = jnp.asarray(variance, dtype=offsets.dtype)
    if length_scale.ndim != 0:
        raise ValueError("length_scale must be scalar")
    scaled_sq = (offsets / length_scale) ** 2
    base = variance * jnp.exp(-0.5 * scaled_sq)
    differences = offsets[..., :, None] - offsets[..., None, :]
    K_local = variance * jnp.exp(-0.5 * (differences / length_scale) ** 2)
    if derivative_order == 1:
        cross = offsets / length_scale**2 * base
        exact = variance / length_scale**2
    else:
        cross = (offsets**2 / length_scale**4 - 1.0 / length_scale**2) * base
        exact = 3.0 * variance / length_scale**4
    return fixed_stencil_operator_error(
        stencil_weights, K_local, cross, jnp.broadcast_to(exact, offsets.shape[:-1])
    )


def linear_stitched_moments(
    site_mean: jnp.ndarray,
    site_variance: jnp.ndarray,
    stencil_indices: jnp.ndarray,
    stencil_weights: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact moments of a stitched linear row for independent local sites."""
    mean = jnp.asarray(site_mean)
    variance = jnp.asarray(site_variance)
    indices = jnp.asarray(stencil_indices)
    weights = jnp.asarray(stencil_weights)
    if indices.shape != weights.shape:
        raise ValueError("stencil_indices and stencil_weights must have equal shape")
    return (
        jnp.sum(weights * mean[indices], axis=-1),
        jnp.sum(weights**2 * variance[indices], axis=-1),
    )


def factorized_linear_stitched_moments(
    site_mean: jnp.ndarray,
    site_variance: jnp.ndarray,
    left_factor: jnp.ndarray,
    right_factor: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Exact stitched moments for L=left_factor@right_factor without forming L."""
    mean = jnp.asarray(site_mean)
    variance = jnp.asarray(site_variance)
    left = jnp.asarray(left_factor)
    right = jnp.asarray(right_factor)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError("left_factor and right_factor have incompatible shapes")
    if right.shape[1] != mean.shape[0] or variance.shape != mean.shape:
        raise ValueError("site moments and operator factors have incompatible shapes")
    coefficient_covariance = (right * variance[None, :]) @ right.T
    stitched_mean = left @ (right @ mean)
    stitched_variance = jnp.einsum("ik,kl,il->i", left, coefficient_covariance, left)
    return stitched_mean, jnp.maximum(stitched_variance, 0.0)


def local_unscented_moments(
    mean: jnp.ndarray,
    covariance: jnp.ndarray,
    fn: Callable[[jnp.ndarray], jnp.ndarray],
    *,
    alpha: float = 1.0,
    beta: float = 2.0,
    kappa: float = 0.0,
    jitter: float = 1e-12,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Unscented-transform moments for a small (optionally batched) vector."""
    mean = jnp.asarray(mean)
    covariance = jnp.asarray(covariance)
    if mean.ndim < 1 or covariance.shape != mean.shape + (mean.shape[-1],):
        raise ValueError("covariance must have shape mean.shape + (mean.shape[-1],)")
    n = mean.shape[-1]
    lam = alpha**2 * (n + kappa) - n
    scale = n + lam
    if scale <= 0.0:
        raise ValueError("unscented-transform scaling n + lambda must be positive")
    eye = jnp.eye(n, dtype=mean.dtype)
    chol = jnp.linalg.cholesky(
        scale * covariance + jnp.asarray(jitter, dtype=mean.dtype) * eye
    )
    directions = jnp.swapaxes(chol, -1, -2)
    sigma = jnp.concatenate(
        [
            mean[..., None, :],
            mean[..., None, :] + directions,
            mean[..., None, :] - directions,
        ],
        axis=-2,
    )
    wm = jnp.full((2 * n + 1,), 1.0 / (2.0 * scale), dtype=mean.dtype)
    wc = wm.at[0].set(lam / scale + (1.0 - alpha**2 + beta))
    wm = wm.at[0].set(lam / scale)
    flat_sigma = sigma.reshape((-1, n))
    flat_values = jax.vmap(lambda point: jnp.atleast_1d(fn(point)))(flat_sigma)
    values = flat_values.reshape(sigma.shape[:-1] + (flat_values.shape[-1],))
    transformed_mean = jnp.einsum("s,...so->...o", wm, values)
    centered = values - transformed_mean[..., None, :]
    transformed_covariance = jnp.einsum("s,...si,...sj->...ij", wc, centered, centered)
    if flat_values.shape[-1] == 1:
        return transformed_mean[..., 0], transformed_covariance[..., 0, 0]
    return transformed_mean, transformed_covariance


def burgers_local_product_moments(
    local_mean: jnp.ndarray,
    local_covariance: jnp.ndarray,
    derivative_weights: jnp.ndarray,
    center_index: int = 1,
    **ut_kwargs,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """UT moments of ``u_i (D_x u)_i`` on a local Burgers stencil."""
    weights = jnp.asarray(derivative_weights)
    if weights.shape != (local_mean.shape[-1],):
        raise ValueError("derivative_weights must match the local stencil width")
    return local_unscented_moments(
        local_mean,
        local_covariance,
        lambda values: values[center_index] * jnp.dot(weights, values),
        **ut_kwargs,
    )


def _validate_callback_covariance(
    covariance: jnp.ndarray, n_sites: int, obs_dim: int
) -> jnp.ndarray:
    """Validate the static shape and runtime diagonal of callback-provided R."""
    covariance = jnp.asarray(covariance)
    allowed = ((obs_dim, obs_dim), (n_sites, obs_dim, obs_dim))
    if covariance.shape not in allowed:
        raise ValueError(
            f"spatial_injection_fn R_eff has shape {covariance.shape}; expected "
            f"{allowed[0]} or {allowed[1]}"
        )

    def _check_diagonal(diagonal):
        values = np.asarray(diagonal)
        if not np.all(np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError(
                "spatial_injection_fn R_eff must have a finite nonnegative diagonal"
            )

    jax.debug.callback(_check_diagonal, jnp.diagonal(covariance, axis1=-2, axis2=-1))
    return covariance


@dataclass(frozen=True)
class SpatialKalmanFilterSmoother:
    """
    Square-root Kalman filter / RTS smoother with spatial coupling.

    Parameters
    ----------
    jitter : float
        Regularisation added to covariance matrices before Cholesky.
    spatial_injection_fn : callable or None
        fn(y_all_t, x_pred_all, P_pred_all, t) -> (y_modified, R_eff)
        Called once per time step with the full spatial batch.
    """

    jitter: float = 1e-12
    spatial_injection_fn: Optional[Callable] = None
    constraint_fn: Optional[Callable] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def filter(
        self,
        A: jnp.ndarray,  # (state_dim, state_dim)  shared
        Qd: jnp.ndarray,  # (state_dim, state_dim)  shared
        y_all: jnp.ndarray,  # (N_x, T, obs_dim)
        H: Optional[jnp.ndarray] = None,  # (obs_dim, state_dim) shared
        R: Optional[jnp.ndarray] = None,  # (obs_dim, obs_dim) shared base
        x0_all: Optional[jnp.ndarray] = None,  # (N_x, state_dim, 1)
        P0_all: Optional[jnp.ndarray] = None,  # (N_x, state_dim, state_dim)
        h: Optional[Callable] = None,
    ) -> dict:
        """Forward filter. Returns histories shaped (N_x, T, ...)."""
        N_x, T, _ = y_all.shape
        state_dim = A.shape[0]
        obs_dim = R.shape[0]
        dtype = y_all.dtype

        # Initial Cholesky factors
        L0_all = jax.vmap(lambda P: _chol_psd(P, self.jitter))(P0_all)

        # Shared zero control
        B_zero = jnp.zeros((state_dim, 1), dtype=dtype)
        u_zero = jnp.zeros((1,), dtype=dtype)

        # Per-partition predict (A, Qd, B, u shared → in_axes None)
        _predict_all = jax.vmap(
            lambda x, L: self._predict(x, L, A, Qd, B_zero, u_zero),
            in_axes=(0, 0),
        )

        # Per-partition update (H shared, R_eff batched → in_axes 0)
        _update_all = jax.vmap(
            lambda xp, Lp, y, R_eff: (
                self._update_nonlinear(xp, Lp, y, h, R_eff)
                if h is not None
                else self._update(xp, Lp, y, H, R_eff)
            ),
            in_axes=(0, 0, 0, 0),
        )

        injection_fn = self.spatial_injection_fn
        # Backward-compat: wrap old 3-arg injections (y, x_pred, t) to new
        # 4-arg API (y, x_pred, P_pred, t). Detection happens once at Python
        # level before the scan so it is safe under JIT.
        if injection_fn is not None:
            try:
                _n_args = len(_inspect.signature(injection_fn).parameters)
            except (ValueError, TypeError):
                _n_args = 4
            if _n_args == 3:
                _orig_inj = injection_fn

                def injection_fn(y_t, x_pred, P_pred, t, _f=_orig_inj):  # noqa: E731
                    return _f(y_t, x_pred, t)

        R_base = jnp.broadcast_to(R[None], (N_x,) + R.shape)  # (N_x, m, m)

        def step(carry, inputs):
            x_all, L_all, total_nll = carry
            y_all_t, t = inputs  # (N_x, obs_dim), scalar

            # 1. Predict all partitions in parallel
            x_pred_all, L_pred_all = _predict_all(x_all, L_all)
            # x_pred_all : (N_x, state_dim, 1)

            # 2. Spatial injection — full (N_x, state_dim, 1) + P_pred available
            R_eff = R_base
            if injection_fn is not None:
                P_pred_all_inj = jax.vmap(lambda L: _sym(L @ L.T))(L_pred_all)
                result = injection_fn(y_all_t, x_pred_all, P_pred_all_inj, t)
                if isinstance(result, tuple) and len(result) == 2:
                    y_all_t, R_ret = result
                    R_ret = _validate_callback_covariance(R_ret, N_x, obs_dim)
                    # Allow shared (obs_dim, obs_dim) or per-partition
                    if R_ret.ndim == 2:
                        R_eff = jnp.broadcast_to(R_ret[None], (N_x,) + R_ret.shape)
                    else:
                        R_eff = R_ret
                else:
                    y_all_t = result

            # 3. Update all partitions in parallel
            x_post_all, L_post_all, nll_all = _update_all(
                x_pred_all, L_pred_all, y_all_t, R_eff
            )
            # x_post_all : (N_x, state_dim, 1)
            # nll_all    : (N_x,)

            # 4. Post-update equality constraint projection (if any)
            _cfn = self.constraint_fn
            if _cfn is not None:
                P_pre = jax.vmap(lambda L: _sym(L @ L.T))(L_post_all)

                def _apply_c(x_col, P):
                    x_c, P_c = _cfn(x_col[:, 0], P, t)
                    return x_c[:, None], P_c

                x_post_all, P_post_c = jax.vmap(_apply_c)(x_post_all, P_pre)
                L_post_all = jax.vmap(lambda P: _chol_psd(P, self.jitter))(P_post_c)

            P_post_all = jax.vmap(lambda L: _sym(L @ L.T))(L_post_all)
            P_pred_all = jax.vmap(lambda L: _sym(L @ L.T))(L_pred_all)

            return (x_post_all, L_post_all, total_nll + jnp.sum(nll_all)), (
                x_post_all[:, :, 0],  # (N_x, state_dim)
                P_post_all,  # (N_x, state_dim, state_dim)
                x_pred_all[:, :, 0],  # (N_x, state_dim)
                P_pred_all,  # (N_x, state_dim, state_dim)
                nll_all,  # (N_x,)
            )

        t_idx = jnp.arange(T, dtype=jnp.int32)
        y_scan = jnp.transpose(y_all, (1, 0, 2))  # (T, N_x, obs_dim)
        init = (x0_all, L0_all, jnp.zeros((), dtype=dtype))

        (xT, LT, total_nll), (x_hist, P_hist, x_pred_hist, P_pred_hist, nll_hist) = (
            jax.lax.scan(step, init, (y_scan, t_idx))
        )
        # scan stacks over T → shapes (T, N_x, ...)

        return {
            # scalar NLL / T  (same convention as SquareRootKalmanFilterSmoother)
            "nll": total_nll / T,
            # transpose to (N_x, T, ...)
            "x_hist": jnp.transpose(x_hist, (1, 0, 2)),
            "P_hist": jnp.transpose(P_hist, (1, 0, 2, 3)),
            "x_pred_hist": jnp.transpose(x_pred_hist, (1, 0, 2)),
            "P_pred_hist": jnp.transpose(P_pred_hist, (1, 0, 2, 3)),
            "nll_hist": jnp.transpose(nll_hist, (1, 0)),  # (N_x, T)
            "xT": xT,
            "LT": LT,
        }

    def filter_nll_only(
        self,
        A: jnp.ndarray,
        Qd: jnp.ndarray,
        y_all: jnp.ndarray,
        H: Optional[jnp.ndarray] = None,
        R: Optional[jnp.ndarray] = None,
        x0_all: Optional[jnp.ndarray] = None,
        P0_all: Optional[jnp.ndarray] = None,
        h: Optional[Callable] = None,
    ) -> dict:
        """Forward filter for training paths that only need scalar NLL."""
        N_x, T, _ = y_all.shape
        state_dim = A.shape[0]
        dtype = y_all.dtype

        L0_all = jax.vmap(lambda P: _chol_psd(P, self.jitter))(P0_all)

        B_zero = jnp.zeros((state_dim, 1), dtype=dtype)
        u_zero = jnp.zeros((1,), dtype=dtype)

        _predict_all = jax.vmap(
            lambda x, L: self._predict(x, L, A, Qd, B_zero, u_zero),
            in_axes=(0, 0),
        )
        _update_all = jax.vmap(
            lambda xp, Lp, y, R_eff: (
                self._update_nonlinear(xp, Lp, y, h, R_eff)
                if h is not None
                else self._update(xp, Lp, y, H, R_eff)
            ),
            in_axes=(0, 0, 0, 0),
        )

        injection_fn = self.spatial_injection_fn
        if injection_fn is not None:
            try:
                _n_args = len(_inspect.signature(injection_fn).parameters)
            except (ValueError, TypeError):
                _n_args = 4
            if _n_args == 3:
                _orig_inj = injection_fn

                def injection_fn(y_t, x_pred, P_pred, t, _f=_orig_inj):  # noqa: E731
                    return _f(y_t, x_pred, t)

        R_base = jnp.broadcast_to(R[None], (N_x,) + R.shape)

        def step(carry, inputs):
            x_all, L_all, total_nll = carry
            y_all_t, t = inputs

            x_pred_all, L_pred_all = _predict_all(x_all, L_all)

            R_eff = R_base
            if injection_fn is not None:
                P_pred_all = jax.vmap(lambda L: _sym(L @ L.T))(L_pred_all)
                result = injection_fn(y_all_t, x_pred_all, P_pred_all, t)
                if isinstance(result, tuple) and len(result) == 2:
                    y_all_t, R_ret = result
                    R_ret = _validate_callback_covariance(R_ret, N_x, R.shape[0])
                    if R_ret.ndim == 2:
                        R_eff = jnp.broadcast_to(R_ret[None], (N_x,) + R_ret.shape)
                    else:
                        R_eff = R_ret
                else:
                    y_all_t = result

            x_post_all, L_post_all, nll_all = _update_all(
                x_pred_all, L_pred_all, y_all_t, R_eff
            )

            _cfn = self.constraint_fn
            if _cfn is not None:
                P_pre = jax.vmap(lambda L: _sym(L @ L.T))(L_post_all)

                def _apply_c(x_col, P):
                    x_c, P_c = _cfn(x_col[:, 0], P, t)
                    return x_c[:, None], P_c

                x_post_all, P_post_c = jax.vmap(_apply_c)(x_post_all, P_pre)
                L_post_all = jax.vmap(lambda P: _chol_psd(P, self.jitter))(P_post_c)

            return (x_post_all, L_post_all, total_nll + jnp.sum(nll_all)), None

        t_idx = jnp.arange(T, dtype=jnp.int32)
        y_scan = jnp.transpose(y_all, (1, 0, 2))
        init = (x0_all, L0_all, jnp.zeros((), dtype=dtype))

        (xT, LT, total_nll), _ = jax.lax.scan(step, init, (y_scan, t_idx))

        return {
            "nll": total_nll / T,
            "xT": xT,
            "LT": LT,
        }

    def smooth(
        self,
        A: jnp.ndarray,
        Qd: jnp.ndarray,
        y_all: jnp.ndarray,
        H: Optional[jnp.ndarray] = None,
        R: Optional[jnp.ndarray] = None,
        x0_all: Optional[jnp.ndarray] = None,
        P0_all: Optional[jnp.ndarray] = None,
        h: Optional[Callable] = None,
    ) -> dict:
        """Forward filter + backward RTS smoother."""
        f_out = self.filter(A, Qd, y_all, H=H, R=R, x0_all=x0_all, P0_all=P0_all, h=h)
        state_dim = A.shape[0]
        dtype = y_all.dtype

        # All (N_x, T, ...) after filter
        x_filt = f_out["x_hist"]  # (N_x, T, state_dim)
        P_filt = f_out["P_hist"]  # (N_x, T, state_dim, state_dim)
        x_pred = f_out["x_pred_hist"]  # (N_x, T, state_dim)
        P_pred = f_out["P_pred_hist"]  # (N_x, T, state_dim, state_dim)

        # Backward RTS — no spatial coupling; vmap over N_x independently
        def smooth_step(carry, inputs):
            x_s_next, P_s_next = carry
            x_f, P_f, x_p_next, P_p_next = inputs

            P_p_safe = P_p_next + jnp.eye(state_dim, dtype=dtype) * self.jitter
            Cross = P_f @ A.T
            G = jnp.linalg.solve(P_p_safe, Cross.T).T

            x_s = x_f + G @ (x_s_next - x_p_next)
            P_s = _sym(P_f + G @ (P_s_next - P_p_next) @ G.T)
            return (x_s, P_s), (x_s, P_s)

        def smooth_one_partition(x_f_p, P_f_p, x_pred_p, P_pred_p):
            # All inputs: (T, state_dim) or (T, state_dim, state_dim)
            x_s_T = x_f_p[-1]
            P_s_T = P_f_p[-1]
            inputs = (
                x_f_p[:-1][::-1],
                P_f_p[:-1][::-1],
                x_pred_p[1:][::-1],
                P_pred_p[1:][::-1],
            )
            _, (x_smooth_rev, P_smooth_rev) = jax.lax.scan(
                smooth_step, (x_s_T, P_s_T), inputs
            )
            x_smooth = jnp.concatenate([x_smooth_rev[::-1], x_s_T[None]], axis=0)
            P_smooth = jnp.concatenate([P_smooth_rev[::-1], P_s_T[None]], axis=0)
            return x_smooth, P_smooth  # (T, state_dim), (T, state_dim, state_dim)

        x_smooth_nx, P_smooth_nx = jax.vmap(smooth_one_partition)(
            x_filt, P_filt, x_pred, P_pred
        )
        # (N_x, T, state_dim), (N_x, T, state_dim, state_dim)

        f_out["x_smooth"] = x_smooth_nx
        f_out["P_smooth"] = P_smooth_nx
        return f_out

    # ------------------------------------------------------------------
    # Internal predict / update  (same maths as SquareRootKalmanFilterSmoother)
    # ------------------------------------------------------------------

    def _predict(self, x, L, A, Qd, B, u_t):
        x_pred = A @ x + B @ jnp.reshape(u_t, (-1, 1))
        P = _sym(L @ L.T)
        P_pred = _sym(A @ P @ A.T + Qd)
        L_pred = _chol_psd(P_pred, jitter=self.jitter)
        return x_pred, L_pred

    def _update(self, x_pred, L_pred, y, H, R):
        import math

        y = jnp.reshape(y, (-1, 1))
        n, m = x_pred.shape[0], y.shape[0]
        dtype = x_pred.dtype
        nan = jnp.asarray(jnp.nan, dtype=dtype)

        obs = jnp.isfinite(y)
        mf = obs.astype(dtype)
        M = jnp.diag(mf[:, 0])

        y_filled = jnp.where(obs, y, H @ x_pred)
        innov = (y_filled - H @ x_pred) * mf

        Hm = M @ H
        Rm = M @ R @ M

        P_pred = _sym(L_pred @ L_pred.T)
        I_m = jnp.eye(m, dtype=dtype)
        S = _sym(M @ (Hm @ P_pred @ Hm.T + Rm) @ M + (I_m - M))

        sign, logdet = jnp.linalg.slogdet(S)
        logdet = jnp.where((sign <= 0) | ~jnp.isfinite(logdet), nan, logdet)
        S_inv_v = jnp.linalg.solve(S, innov)
        mahal = jnp.nansum(
            jnp.where(jnp.isfinite(innov * S_inv_v), innov * S_inv_v, nan)
        )
        n_obs = jnp.sum(mf)
        nll = 0.5 * (
            n_obs * jnp.log(jnp.asarray(2.0 * math.pi, dtype=dtype))
            + jnp.nansum(jnp.array([logdet]))
            + mahal
        )

        K = jnp.linalg.solve(S, Hm @ P_pred).T
        x_post = x_pred + K @ innov
        I_KH = jnp.eye(n, dtype=dtype) - K @ Hm
        P_post = _sym(I_KH @ P_pred @ I_KH.T + K @ Rm @ K.T)

        x_post = jnp.where(jnp.isfinite(x_post), x_post, x_pred)
        P_post = jnp.where(jnp.isfinite(P_post), P_post, P_pred)
        L_post = _chol_psd(P_post, jitter=self.jitter)

        return x_post, L_post, nll

    def _update_nonlinear(self, x_pred, L_pred, y, h, R):
        x_flat = x_pred[:, 0]

        def h_flat(x_vec):
            return jnp.reshape(
                jnp.asarray(h(jnp.reshape(x_vec, (-1, 1))), dtype=x_pred.dtype), (-1,)
            )

        y_pred = jnp.reshape(h_flat(x_flat), (-1, 1))
        H = jax.jacfwd(h_flat)(x_flat)
        y = jnp.reshape(y, (-1, 1))
        y_linearized = y - y_pred + H @ x_pred
        return self._update(x_pred, L_pred, y_linearized, H, R)
