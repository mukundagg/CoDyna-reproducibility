import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp
from jax.tree_util import register_pytree_node_class


def _sym(M: jnp.ndarray) -> jnp.ndarray:
    """
    Fix for numerical inconsistencies to ensure symmetricity since,
    (M + M.T).T = (M.T + M) [equality ensured by commutativity]
    """
    return 0.5 * (M + M.T)


def _chol_psd(M: jnp.ndarray, jitter: float = 1e-12) -> jnp.ndarray:
    """
    Cholesky decomposition requires a strictly positive definite matrix M.
    Only then M = L@L.T; In practice floating point errors accumulate and we
    must enforce this to return lower-triangular Cholesky of a PSD matrix.
    """
    M = _sym(M)
    w, U = jnp.linalg.eigh(M)
    w = jnp.maximum(w, jitter)
    M2 = _sym((U * w[None, :]) @ U.T)  # Rebuild via Spectral decomposition
    return jnp.linalg.cholesky(M2)


@register_pytree_node_class
@dataclass(frozen=True)
class SquareRootKalmanFilterSmoother:
    """
    Square Root KF carry with KF2-level gradient robustness.
    Includes forward filtering and backward RTS smoothing.
    """

    jitter: float = 1e-12

    measurement_injection_fn: Optional[Callable] = None
    constraint_fn: Optional[Callable] = None

    def tree_flatten(self):
        children = (self.measurement_injection_fn, self.constraint_fn)
        aux = {"jitter": self.jitter}
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(
            **aux, measurement_injection_fn=children[0], constraint_fn=children[1]
        )

    def init_filter(self, n, *, dtype=jnp.float64, x0=None, P0=None):
        if x0 is None:
            x = jnp.zeros((n, 1), dtype=dtype)
        else:
            x = jnp.reshape(jnp.asarray(x0, dtype=dtype), (n, 1))

        P0 = jnp.eye(n, dtype=dtype) if P0 is None else jnp.asarray(P0, dtype=dtype)
        L = _chol_psd(P0, jitter=self.jitter)
        return x, L

    def _predict(self, x, L, A, Qd, B, u_t):
        # x_pred = A x + B u_t  (B and u_t are zeros when no control is provided)
        x_pred = A @ x + B @ jnp.reshape(u_t, (-1, 1))
        P = _sym(L @ L.T)
        P_pred = _sym(A @ P @ A.T + Qd)
        L_pred = _chol_psd(P_pred, jitter=self.jitter)
        return x_pred, L_pred

    def _update(self, x_pred, L_pred, y, H, R):
        y = jnp.reshape(y, (-1, 1))
        n = x_pred.shape[0]
        m = y.shape[0]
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
        S = Hm @ P_pred @ Hm.T + Rm
        S = _sym(M @ S @ M + (I_m - M))

        sign, logdet = jnp.linalg.slogdet(S)
        logdet = jnp.where((sign <= 0) | ~jnp.isfinite(logdet), nan, logdet)

        S_inv_v = jnp.linalg.solve(S, innov)
        mahal_el = innov * S_inv_v
        mahal_el = jnp.where(jnp.isfinite(mahal_el), mahal_el, nan)
        mahal = jnp.nansum(mahal_el)

        n_obs = jnp.sum(mf)
        const = n_obs * jnp.log(jnp.asarray(2.0 * math.pi, dtype=dtype))
        nll = 0.5 * (const + jnp.nansum(jnp.array([logdet])) + mahal)

        Hm_P = Hm @ P_pred
        K = jnp.linalg.solve(S, Hm_P).T

        x_post_raw = x_pred + K @ innov
        I_KH = jnp.eye(n, dtype=dtype) - K @ Hm
        P_post_raw = _sym(I_KH @ P_pred @ I_KH.T + K @ Rm @ K.T)

        x_post = jnp.where(jnp.isfinite(x_post_raw), x_post_raw, x_pred)
        P_post = jnp.where(jnp.isfinite(P_post_raw), P_post_raw, P_pred)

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

    # Single scan step
    def _step(
        self,
        carry,
        inputs_t,
        *,
        A,
        Qd,
        H,
        h,
        R,
        B,
        skip_first_predict,
        measurement_injection_fn,
        inject_state_history: bool = False,
        constraint_fn=None,
    ):
        x, L, total_nll, x_hist_buffer = carry
        y_t, t, u_t = inputs_t

        def do_pred(_):
            return self._predict(x, L, A, Qd, B, u_t)

        def no_pred(_):
            return jnp.reshape(x, (-1, 1)), L

        x_pred, L_pred = jax.lax.cond(
            skip_first_predict & (t == 0), no_pred, do_pred, operand=None
        )

        R_eff = R
        if measurement_injection_fn is not None:
            if inject_state_history:
                result = measurement_injection_fn(y_t, x_pred, t, u_t, x_hist_buffer)
            else:
                result = measurement_injection_fn(y_t, x_pred, t, u_t)

            if isinstance(result, tuple) and len(result) == 2:
                y_t, R_eff = result
            else:
                y_t = result

        if h is not None:
            x_post, L_post, nll_t = self._update_nonlinear(
                x_pred, L_pred, y_t, h, R_eff
            )
        else:
            x_post, L_post, nll_t = self._update(x_pred, L_pred, y_t, H, R_eff)

        # Post-update equality constraint projection
        if constraint_fn is not None:
            P_post_pre = _sym(L_post @ L_post.T)
            x_c, P_c = constraint_fn(x_post[:, 0], P_post_pre, t)
            x_post = jnp.reshape(x_c, (-1, 1))
            L_post = _chol_psd(P_c, jitter=self.jitter)

        P_post = _sym(L_post @ L_post.T)
        P_pred_sym = _sym(L_pred @ L_pred.T)

        # Update history buffer with the corrected (filtered) state mean
        x_hist_buffer = x_hist_buffer.at[t].set(x_post[:, 0])

        return (x_post, L_post, total_nll + nll_t, x_hist_buffer), (
            x_post[:, 0],
            P_post,
            x_pred[:, 0],
            P_pred_sym,
            nll_t,
        )

    # Full filter
    def filter_nll(
        self,
        A,
        Qd,
        y,
        H=None,
        R=None,
        h=None,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
        measurement_injection_fn: Optional[Callable] = None,
        constraint_fn: Optional[Callable] = None,
        inject_state_history: bool = False,
        return_pred_means=True,
        return_pred_covs=True,
        return_nll_hist=False,
        B=None,
        u=None,
        jitter=None,
        return_pred=False,
    ) -> Dict:

        A = jnp.asarray(A)
        Qd = jnp.asarray(Qd)
        y = jnp.asarray(y)
        R = jnp.asarray(R)
        H = None if H is None else jnp.asarray(H)

        n, T, dtype = A.shape[0], y.shape[0], A.dtype

        _meas_fn = (
            measurement_injection_fn
            if measurement_injection_fn is not None
            else self.measurement_injection_fn
        )
        _constraint_fn = (
            constraint_fn if constraint_fn is not None else self.constraint_fn
        )

        # Resolve B and u — default to zeros so B@u = 0 when not provided.
        # u_dim inferred from u if given, otherwise 1 (scalar dummy).
        u_dim = u.shape[-1] if u is not None else 1
        B_eff = (
            jnp.zeros((n, u_dim), dtype=dtype)
            if B is None
            else jnp.asarray(B, dtype=dtype)
        )
        u_eff = (
            jnp.zeros((T, u_dim), dtype=dtype)
            if u is None
            else jnp.asarray(u, dtype=dtype)
        )

        x, L = self.init_filter(n, dtype=dtype, x0=x0, P0=P0)

        # History buffer: stores corrected (filtered) state means up to current t-1
        x_hist_buffer = jnp.zeros((T, n), dtype=dtype)

        init = (x, L, jnp.zeros((), dtype=dtype), x_hist_buffer)
        t_idx = jnp.arange(T, dtype=jnp.int32)

        # Discard final buffer from carry (captured in x_hist instead)
        (xT, LT, total_nll, _), (x_hist, P_hist, x_pred_hist, P_pred_hist, nll_hist) = (
            jax.lax.scan(
                lambda c, i: self._step(
                    c,
                    i,
                    A=A,
                    Qd=Qd,
                    H=H,
                    h=h,
                    R=R,
                    B=B_eff,
                    skip_first_predict=skip_first_predict,
                    measurement_injection_fn=_meas_fn,
                    inject_state_history=inject_state_history,
                    constraint_fn=_constraint_fn,
                ),
                init,
                (y, t_idx, u_eff),
            )
        )

        out = {
            "nll": total_nll / T,
            "xT": xT,
            "PT": LT @ LT.T,
            "LT": LT,
            "x_pred_hist": x_pred_hist,
            "P_pred_hist": P_pred_hist,
        }
        if return_pred_means:
            out["x_hist"] = x_hist
        if return_pred_covs:
            out["P_hist"] = P_hist
        if return_nll_hist:
            out["nll_hist"] = nll_hist
        return out

    def filter_nll_only(
        self,
        A,
        Qd,
        y,
        H=None,
        R=None,
        h=None,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
        measurement_injection_fn: Optional[Callable] = None,
        constraint_fn: Optional[Callable] = None,
        inject_state_history: bool = False,
        B=None,
        u=None,
    ) -> Dict:
        """Forward filter for training paths that only need scalar NLL."""
        if inject_state_history:
            out = self.filter_nll(
                A=A,
                Qd=Qd,
                y=y,
                H=H,
                R=R,
                h=h,
                x0=x0,
                P0=P0,
                skip_first_predict=skip_first_predict,
                measurement_injection_fn=measurement_injection_fn,
                constraint_fn=constraint_fn,
                inject_state_history=inject_state_history,
                return_pred_means=False,
                return_pred_covs=False,
                return_nll_hist=False,
                B=B,
                u=u,
            )
            return {
                "nll": out["nll"],
                "xT": out["xT"],
                "PT": out["PT"],
                "LT": out["LT"],
            }

        A = jnp.asarray(A)
        Qd = jnp.asarray(Qd)
        y = jnp.asarray(y)
        R = jnp.asarray(R)
        H = None if H is None else jnp.asarray(H)

        n, T, dtype = A.shape[0], y.shape[0], A.dtype
        _meas_fn = (
            measurement_injection_fn
            if measurement_injection_fn is not None
            else self.measurement_injection_fn
        )
        _constraint_fn = (
            constraint_fn if constraint_fn is not None else self.constraint_fn
        )

        u_dim = u.shape[-1] if u is not None else 1
        B_eff = (
            jnp.zeros((n, u_dim), dtype=dtype)
            if B is None
            else jnp.asarray(B, dtype=dtype)
        )
        u_eff = (
            jnp.zeros((T, u_dim), dtype=dtype)
            if u is None
            else jnp.asarray(u, dtype=dtype)
        )

        x, L = self.init_filter(n, dtype=dtype, x0=x0, P0=P0)

        def step(carry, inputs_t):
            x, L, total_nll = carry
            y_t, t, u_t = inputs_t

            def do_pred(_):
                return self._predict(x, L, A, Qd, B_eff, u_t)

            def no_pred(_):
                return jnp.reshape(x, (-1, 1)), L

            x_pred, L_pred = jax.lax.cond(
                skip_first_predict & (t == 0), no_pred, do_pred, operand=None
            )

            R_eff = R
            if _meas_fn is not None:
                result = _meas_fn(y_t, x_pred, t, u_t)
                if isinstance(result, tuple) and len(result) == 2:
                    y_t, R_eff = result
                else:
                    y_t = result

            if h is not None:
                x_post, L_post, nll_t = self._update_nonlinear(
                    x_pred, L_pred, y_t, h, R_eff
                )
            else:
                x_post, L_post, nll_t = self._update(x_pred, L_pred, y_t, H, R_eff)

            if _constraint_fn is not None:
                P_post_pre = _sym(L_post @ L_post.T)
                x_c, P_c = _constraint_fn(x_post[:, 0], P_post_pre, t)
                x_post = jnp.reshape(x_c, (-1, 1))
                L_post = _chol_psd(P_c, jitter=self.jitter)

            return (x_post, L_post, total_nll + nll_t), None

        t_idx = jnp.arange(T, dtype=jnp.int32)
        init = (x, L, jnp.zeros((), dtype=dtype))
        (xT, LT, total_nll), _ = jax.lax.scan(step, init, (y, t_idx, u_eff))
        return {
            "nll": total_nll / T,
            "xT": xT,
            "PT": LT @ LT.T,
            "LT": LT,
        }

    # RTS Smoother
    def smooth(
        self,
        A,
        Qd,
        y,
        H,
        R,
        h=None,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
        measurement_injection_fn: Optional[Callable] = None,
        constraint_fn: Optional[Callable] = None,
        inject_state_history: bool = False,
        B=None,
        u=None,
    ) -> Dict:
        """
        Runs the forward filter followed by the backward RTS smoother.
        """
        A = jnp.asarray(A)
        n, dtype = A.shape[0], A.dtype

        # 1. Forward Pass (Filter)
        f_out = self.filter_nll(
            A,
            Qd,
            y,
            H,
            R,
            h=h,
            x0=x0,
            P0=P0,
            skip_first_predict=skip_first_predict,
            measurement_injection_fn=measurement_injection_fn,
            constraint_fn=constraint_fn,
            inject_state_history=inject_state_history,
            return_pred_means=True,
            return_pred_covs=True,
            B=B,
            u=u,
        )

        x_filt = f_out["x_hist"]  # (T, n)
        P_filt = f_out["P_hist"]  # (T, n, n)
        x_pred = f_out["x_pred_hist"]  # (T, n)
        P_pred = f_out["P_pred_hist"]  # (T, n, n)

        # 2. Backward Pass (Smoother)
        x_s_T = x_filt[-1]
        P_s_T = P_filt[-1]

        def smooth_step(carry, inputs):
            x_s_next, P_s_next = carry
            x_f, P_f, x_p_next, P_p_next = inputs

            x_f_col = jnp.reshape(x_f, (-1, 1))
            x_p_next_col = jnp.reshape(x_p_next, (-1, 1))
            x_s_next_col = jnp.reshape(x_s_next, (-1, 1))

            P_p_next_safe = P_p_next + jnp.eye(n, dtype=dtype) * self.jitter

            Cross = P_f @ A.T
            G = jnp.linalg.solve(P_p_next_safe, Cross.T).T

            x_s = x_f_col + G @ (x_s_next_col - x_p_next_col)
            P_s = P_f + G @ (P_s_next - P_p_next) @ G.T
            P_s = _sym(P_s)

            return (x_s[:, 0], P_s), (x_s[:, 0], P_s)

        inputs = (
            x_filt[:-1][::-1],
            P_filt[:-1][::-1],
            x_pred[1:][::-1],
            P_pred[1:][::-1],
        )

        _, (x_smooth_rev, P_smooth_rev) = jax.lax.scan(
            smooth_step, (x_s_T, P_s_T), inputs
        )

        x_smooth = jnp.concatenate([x_smooth_rev[::-1], x_s_T[None, ...]], axis=0)
        P_smooth = jnp.concatenate([P_smooth_rev[::-1], P_s_T[None, ...]], axis=0)

        f_out["x_smooth"] = x_smooth
        f_out["P_smooth"] = P_smooth

        return f_out


# ---------------------------------------------------------------------------
# Constraint-function factories
# ---------------------------------------------------------------------------


def make_linear_constraint_fn(D, d):
    """Equality constraint fn for linear g(x) = D @ x = d(t).

    Parameters
    ----------
    D : array (m, n) or (n,)  — constraint matrix (broadcast to (1, n) if 1-D)
    d : scalar | (m,) | (T, m) | callable t -> (m,)
        - scalar / (m,) : constant constraint RHS
        - (T, m) or (T,): time-varying, indexed as d[t]
        - callable       : called as d(t) at each step

    Returns
    -------
    constraint_fn(x, P, t) -> (x_c, P_c)
        x  : (n,), P : (n, n), t : int  →  x_c : (n,), P_c : (n, n)
    """
    D = jnp.asarray(D, dtype=jnp.float64)
    if D.ndim == 1:
        D = D[None, :]

    if callable(d):

        def _get_d(t):
            return jnp.reshape(d(t), (-1,))
    else:
        _d_arr = jnp.asarray(d, dtype=jnp.float64)
        if _d_arr.ndim >= 2:

            def _get_d(t):
                return _d_arr[t]
        else:
            _d_const = jnp.reshape(_d_arr, (-1,))

            def _get_d(t):
                return _d_const

    def constraint_fn(x, P, t):
        n = x.shape[0]
        d_t = _get_d(t)
        residual = d_t - D @ x
        DPD = D @ P @ D.T
        K_c = jnp.linalg.solve(DPD, D @ P).T
        x_c = x + K_c @ residual
        P_c = _sym((jnp.eye(n, dtype=x.dtype) - K_c @ D) @ P)
        return x_c, P_c

    return constraint_fn


def make_ekf_constraint_fn(g, d):
    """Equality constraint fn for nonlinear g(x) = d(t) via EKF linearisation.

    Parameters
    ----------
    g : callable x (n,) -> (m,)  — nonlinear constraint function
    d : scalar | (m,) | (T, m) | callable t -> (m,)  — RHS (same as linear factory)

    Returns
    -------
    constraint_fn(x, P, t) -> (x_c, P_c)
        Uses jax.jacfwd to linearise g at the posterior mean each step.
    """
    if callable(d):

        def _get_d(t):
            return jnp.reshape(d(t), (-1,))
    else:
        _d_arr = jnp.asarray(d, dtype=jnp.float64)
        if _d_arr.ndim >= 2:

            def _get_d(t):
                return _d_arr[t]
        else:
            _d_const = jnp.reshape(_d_arr, (-1,))

            def _get_d(t):
                return _d_const

    def constraint_fn(x, P, t):
        n = x.shape[0]
        d_t = _get_d(t)
        G = jax.jacfwd(g)(x)
        if G.ndim == 1:
            G = G[None, :]
        residual = d_t - g(x).reshape(-1)
        GPG = G @ P @ G.T
        K_c = jnp.linalg.solve(GPG, G @ P).T
        x_c = x + K_c @ residual
        P_c = _sym((jnp.eye(n, dtype=x.dtype) - K_c @ G) @ P)
        return x_c, P_c

    return constraint_fn
