import os
from dataclasses import dataclass
from typing import Callable, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")

import jax
import jax.numpy as jnp

from codyna.estimators.square_root_kalman import _chol_psd, _sym
from codyna.estimators.square_root_kalman_nonlinear_meas import _eval_h, _jac_h


@dataclass(frozen=True)
class SpatialKalmanFilterSmootherNonlinearMeas:
    """
    Spatial square-root KF / RTS smoother with nonlinear measurement h(x).
    Each partition uses the Jacobian of h at its predicted state in the update.
    """

    jitter: float = 1e-12
    spatial_injection_fn: Optional[Callable] = None
    constraint_fn: Optional[Callable] = None

    def filter(
        self,
        A: jnp.ndarray,
        Qd: jnp.ndarray,
        y_all: jnp.ndarray,
        h: Callable,
        R: jnp.ndarray,
        x0_all: jnp.ndarray,
        P0_all: jnp.ndarray,
    ) -> dict:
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
            lambda xp, Lp, y, R_eff: self._update(xp, Lp, y, h, R_eff),
            in_axes=(0, 0, 0, 0),
        )

        injection_fn = self.spatial_injection_fn
        R_base = jnp.broadcast_to(R[None], (N_x,) + R.shape)

        def step(carry, inputs):
            x_all, L_all, total_nll = carry
            y_all_t, t = inputs

            x_pred_all, L_pred_all = _predict_all(x_all, L_all)

            R_eff = R_base
            if injection_fn is not None:
                result = injection_fn(y_all_t, x_pred_all, t)
                if isinstance(result, tuple) and len(result) == 2:
                    y_all_t, R_ret = result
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

            P_post_all = jax.vmap(lambda L: _sym(L @ L.T))(L_post_all)
            P_pred_all = jax.vmap(lambda L: _sym(L @ L.T))(L_pred_all)

            return (x_post_all, L_post_all, total_nll + jnp.sum(nll_all)), (
                x_post_all[:, :, 0],
                P_post_all,
                x_pred_all[:, :, 0],
                P_pred_all,
                nll_all,
            )

        t_idx = jnp.arange(T, dtype=jnp.int32)
        y_scan = jnp.transpose(y_all, (1, 0, 2))
        init = (x0_all, L0_all, jnp.zeros((), dtype=dtype))

        (xT, LT, total_nll), (x_hist, P_hist, x_pred_hist, P_pred_hist, nll_hist) = (
            jax.lax.scan(step, init, (y_scan, t_idx))
        )

        return {
            "nll": total_nll / T,
            "x_hist": jnp.transpose(x_hist, (1, 0, 2)),
            "P_hist": jnp.transpose(P_hist, (1, 0, 2, 3)),
            "x_pred_hist": jnp.transpose(x_pred_hist, (1, 0, 2)),
            "P_pred_hist": jnp.transpose(P_pred_hist, (1, 0, 2, 3)),
            "nll_hist": jnp.transpose(nll_hist, (1, 0)),
            "xT": xT,
            "LT": LT,
        }

    def smooth(
        self,
        A: jnp.ndarray,
        Qd: jnp.ndarray,
        y_all: jnp.ndarray,
        h: Callable,
        R: jnp.ndarray,
        x0_all: jnp.ndarray,
        P0_all: jnp.ndarray,
    ) -> dict:
        f_out = self.filter(A, Qd, y_all, h, R, x0_all, P0_all)
        state_dim = A.shape[0]
        dtype = y_all.dtype

        x_filt = f_out["x_hist"]
        P_filt = f_out["P_hist"]
        x_pred = f_out["x_pred_hist"]
        P_pred = f_out["P_pred_hist"]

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
            return x_smooth, P_smooth

        x_smooth_nx, P_smooth_nx = jax.vmap(smooth_one_partition)(
            x_filt, P_filt, x_pred, P_pred
        )

        f_out["x_smooth"] = x_smooth_nx
        f_out["P_smooth"] = P_smooth_nx
        return f_out

    def _predict(self, x, L, A, Qd, B, u_t):
        x_pred = A @ x + B @ jnp.reshape(u_t, (-1, 1))
        P = _sym(L @ L.T)
        P_pred = _sym(A @ P @ A.T + Qd)
        L_pred = _chol_psd(P_pred, jitter=self.jitter)
        return x_pred, L_pred

    def _update(self, x_pred, L_pred, y, h, R):
        import math

        y = jnp.reshape(y, (-1, 1))
        n, m = x_pred.shape[0], y.shape[0]
        dtype = x_pred.dtype
        nan = jnp.asarray(jnp.nan, dtype=dtype)

        h_x_pred = _eval_h(h, x_pred)
        H = _jac_h(h, x_pred)

        obs = jnp.isfinite(y)
        mf = obs.astype(dtype)
        M = jnp.diag(mf[:, 0])

        y_filled = jnp.where(obs, y, h_x_pred)
        innov = (y_filled - h_x_pred) * mf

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
