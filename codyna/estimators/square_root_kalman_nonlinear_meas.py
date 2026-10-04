import math
import os
from dataclasses import dataclass
from typing import Callable, Dict, Optional

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

from codyna.estimators.square_root_kalman import _chol_psd, _sym


def _eval_h(h: Callable, x: jnp.ndarray) -> jnp.ndarray:
    return jnp.reshape(jnp.asarray(h(x), dtype=x.dtype), (-1, 1))


def _jac_h(h: Callable, x: jnp.ndarray) -> jnp.ndarray:
    x_flat = jnp.reshape(x, (-1,))

    def h_flat(x_vec):
        x_col = jnp.reshape(x_vec, (-1, 1))
        return jnp.reshape(jnp.asarray(h(x_col), dtype=x.dtype), (-1,))

    return jax.jacfwd(h_flat)(x_flat)


@register_pytree_node_class
@dataclass(frozen=True)
class SquareRootKalmanFilterSmootherNonlinearMeas:
    """
    Square-root KF / RTS smoother with nonlinear measurement operator h(x).
    The update step uses the Unscented Transform (UKF) — no Jacobian computed.
    Sigma points propagate through h directly, avoiding EKF linearisation error
    and the P-covariance corruption that occurs with sharp nonlinearities.
    """

    jitter: float = 1e-12
    alpha: float = 1.0   # UT spread (1.0 keeps n+lambda=n+kappa > 0)
    beta: float = 2.0    # prior knowledge of distribution (2.0 = Gaussian)
    kappa: float = 1.0   # secondary scaling (n+kappa=5 > 0 for n=4)
    measurement_injection_fn: Optional[Callable] = None
    constraint_fn: Optional[Callable] = None

    def tree_flatten(self):
        children = (self.measurement_injection_fn, self.constraint_fn)
        aux = {
            "jitter": self.jitter,
            "alpha": self.alpha,
            "beta": self.beta,
            "kappa": self.kappa,
        }
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(**aux, measurement_injection_fn=children[0], constraint_fn=children[1])

    def init_filter(self, n, *, dtype=jnp.float64, x0=None, P0=None):
        if x0 is None:
            x = jnp.zeros((n, 1), dtype=dtype)
        else:
            x = jnp.reshape(jnp.asarray(x0, dtype=dtype), (n, 1))

        P0 = jnp.eye(n, dtype=dtype) if P0 is None else jnp.asarray(P0, dtype=dtype)
        L = _chol_psd(P0, jitter=self.jitter)
        return x, L

    def _predict(self, x, L, A, Qd, B, u_t):
        x_pred = A @ x + B @ jnp.reshape(u_t, (-1, 1))
        P = _sym(L @ L.T)
        P_pred = _sym(A @ P @ A.T + Qd)
        L_pred = _chol_psd(P_pred, jitter=self.jitter)
        return x_pred, L_pred

    def _update(self, x_pred, L_pred, y, h, R):
        y = jnp.reshape(y, (-1, 1))
        n = x_pred.shape[0]
        m = y.shape[0]
        dtype = x_pred.dtype
        nan = jnp.asarray(jnp.nan, dtype=dtype)

        # ------------------------------------------------------------------
        # Unscented Transform: build 2n+1 sigma points, propagate through h
        # No Jacobian computed — avoids P-corruption from sharp nonlinearities
        # ------------------------------------------------------------------
        lam = self.alpha ** 2 * (n + self.kappa) - n  # UT scaling factor

        P_pred = _sym(L_pred @ L_pred.T)
        scale = jnp.sqrt(jnp.asarray(n + lam, dtype=dtype))
        cols = scale * L_pred                           # scaled Cholesky columns
        x_flat = x_pred[:, 0]                          # (n,)

        sigma = jnp.concatenate([
            x_flat[None, :],                            # centre point
            x_flat[None, :] + cols.T,                  # + perturbations
            x_flat[None, :] - cols.T,                  # - perturbations
        ], axis=0)                                      # (2n+1, n)

        W0m = lam / (n + lam)
        W0c = W0m + (1.0 - self.alpha ** 2 + self.beta)
        Wi = 0.5 / (n + lam)
        Wm = jnp.concatenate([jnp.array([W0m], dtype=dtype),
                               jnp.full(2 * n, Wi, dtype=dtype)])
        Wc = jnp.concatenate([jnp.array([W0c], dtype=dtype),
                               jnp.full(2 * n, Wi, dtype=dtype)])

        def eval_h_flat(s):
            return jnp.reshape(
                jnp.asarray(h(jnp.reshape(s, (-1, 1))), dtype=dtype), (-1,)
            )

        y_sigma = jax.vmap(eval_h_flat)(sigma)          # (2n+1, m)
        y_hat = jnp.einsum("i,ij->j", Wm, y_sigma)[:, None]  # (m, 1)

        # ------------------------------------------------------------------
        # Missing-data mask (same convention as previous EKF)
        # ------------------------------------------------------------------
        obs = jnp.isfinite(y)
        mf = obs.astype(dtype)
        M = jnp.diag(mf[:, 0])
        I_m = jnp.eye(m, dtype=dtype)

        y_filled = jnp.where(obs, y, y_hat)
        innov = (y_filled - y_hat) * mf                 # (m, 1)

        # Uncentred residuals for covariance estimation
        dy = y_sigma - y_hat.T                          # (2n+1, m)
        dx = sigma - x_flat[None, :]                    # (2n+1, n)

        S_full = jnp.einsum("i,ij,ik->jk", Wc, dy, dy) + R   # (m, m)
        Cxy = jnp.einsum("i,ij,ik->jk", Wc, dx, dy)          # (n, m)

        # Apply mask: zero cross-cov / identity S for unobserved channels
        Sm = _sym(M @ S_full @ M + (I_m - M))
        Cxym = Cxy @ M                                  # (n, m)

        # ------------------------------------------------------------------
        # NLL (identical bookkeeping to EKF version)
        # ------------------------------------------------------------------
        sign, logdet = jnp.linalg.slogdet(Sm)
        logdet = jnp.where((sign <= 0) | ~jnp.isfinite(logdet), nan, logdet)
        S_inv_v = jnp.linalg.solve(Sm, innov)
        mahal_el = innov * S_inv_v
        mahal_el = jnp.where(jnp.isfinite(mahal_el), mahal_el, nan)
        mahal = jnp.nansum(mahal_el)
        n_obs = jnp.sum(mf)
        const = n_obs * jnp.log(jnp.asarray(2.0 * math.pi, dtype=dtype))
        nll = 0.5 * (const + jnp.nansum(jnp.array([logdet])) + mahal)

        # ------------------------------------------------------------------
        # Kalman gain and state / covariance update
        # P_post = P_pred - K @ Sm @ K.T  (standard UKF update, always PSD
        # when sigma points are well-conditioned)
        # ------------------------------------------------------------------
        K = jnp.linalg.solve(Sm, Cxym.T).T             # (n, m)
        x_post_raw = x_pred + K @ innov
        P_post_raw = _sym(P_pred - K @ Sm @ K.T)

        x_post = jnp.where(jnp.isfinite(x_post_raw), x_post_raw, x_pred)
        P_post = jnp.where(jnp.isfinite(P_post_raw), P_post_raw, P_pred)

        L_post = _chol_psd(P_post, jitter=self.jitter)
        return x_post, L_post, nll

    def _step(
        self,
        carry,
        inputs_t,
        *,
        A,
        Qd,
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

        x_post, L_post, nll_t = self._update(x_pred, L_pred, y_t, h, R_eff)

        if constraint_fn is not None:
            P_post_pre = _sym(L_post @ L_post.T)
            x_c, P_c = constraint_fn(x_post[:, 0], P_post_pre, t)
            x_post = jnp.reshape(x_c, (-1, 1))
            L_post = _chol_psd(P_c, jitter=self.jitter)

        P_post = _sym(L_post @ L_post.T)
        P_pred_sym = _sym(L_pred @ L_pred.T)
        x_hist_buffer = x_hist_buffer.at[t].set(x_post[:, 0])

        return (x_post, L_post, total_nll + nll_t, x_hist_buffer), (
            x_post[:, 0],
            P_post,
            x_pred[:, 0],
            P_pred_sym,
            nll_t,
        )

    def filter_nll(
        self,
        A,
        Qd,
        y,
        h,
        R,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
        measurement_injection_fn: Optional[Callable] = None,
        inject_state_history: bool = False,
        constraint_fn: Optional[Callable] = None,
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

        n, T, dtype = A.shape[0], y.shape[0], A.dtype

        _meas_fn = (
            measurement_injection_fn
            if measurement_injection_fn is not None
            else self.measurement_injection_fn
        )
        _constraint_fn = (
            constraint_fn
            if constraint_fn is not None
            else self.constraint_fn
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
        x_hist_buffer = jnp.zeros((T, n), dtype=dtype)

        init = (x, L, jnp.zeros((), dtype=dtype), x_hist_buffer)
        t_idx = jnp.arange(T, dtype=jnp.int32)

        (xT, LT, total_nll, _), (x_hist, P_hist, x_pred_hist, P_pred_hist, nll_hist) = (
            jax.lax.scan(
                lambda c, i: self._step(
                    c,
                    i,
                    A=A,
                    Qd=Qd,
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
        if h is None:
            raise ValueError("Nonlinear measurement filtering requires h.")

        A = jnp.asarray(A)
        Qd = jnp.asarray(Qd)
        y = jnp.asarray(y)
        R = jnp.asarray(R)

        n, T, dtype = A.shape[0], y.shape[0], A.dtype
        _meas_fn = (
            measurement_injection_fn
            if measurement_injection_fn is not None
            else self.measurement_injection_fn
        )
        _constraint_fn = (
            constraint_fn
            if constraint_fn is not None
            else self.constraint_fn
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
        x_hist_buffer = jnp.zeros((T, n), dtype=dtype)

        def step(carry, inputs_t):
            x, L, total_nll, x_hist_buffer = carry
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
                if inject_state_history:
                    result = _meas_fn(y_t, x_pred, t, u_t, x_hist_buffer)
                else:
                    result = _meas_fn(y_t, x_pred, t, u_t)

                if isinstance(result, tuple) and len(result) == 2:
                    y_t, R_eff = result
                else:
                    y_t = result

            x_post, L_post, nll_t = self._update(x_pred, L_pred, y_t, h, R_eff)

            if _constraint_fn is not None:
                P_post_pre = _sym(L_post @ L_post.T)
                x_c, P_c = _constraint_fn(x_post[:, 0], P_post_pre, t)
                x_post = jnp.reshape(x_c, (-1, 1))
                L_post = _chol_psd(P_c, jitter=self.jitter)

            x_hist_buffer = x_hist_buffer.at[t].set(x_post[:, 0])
            return (x_post, L_post, total_nll + nll_t, x_hist_buffer), None

        t_idx = jnp.arange(T, dtype=jnp.int32)
        init = (x, L, jnp.zeros((), dtype=dtype), x_hist_buffer)
        (xT, LT, total_nll, _), _ = jax.lax.scan(step, init, (y, t_idx, u_eff))

        out = {
            "nll": total_nll / T,
            "xT": xT,
            "PT": LT @ LT.T,
            "LT": LT,
        }
        return {
            "nll": out["nll"],
            "xT": out["xT"],
            "PT": out["PT"],
            "LT": out["LT"],
        }

    def smooth(
        self,
        A,
        Qd,
        y,
        h,
        R,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
        measurement_injection_fn: Optional[Callable] = None,
        inject_state_history: bool = False,
        constraint_fn: Optional[Callable] = None,
        B=None,
        u=None,
    ) -> Dict:
        A = jnp.asarray(A)
        n, dtype = A.shape[0], A.dtype

        f_out = self.filter_nll(
            A,
            Qd,
            y,
            h,
            R,
            x0=x0,
            P0=P0,
            skip_first_predict=skip_first_predict,
            measurement_injection_fn=measurement_injection_fn,
            inject_state_history=inject_state_history,
            constraint_fn=constraint_fn,
            return_pred_means=True,
            return_pred_covs=True,
            B=B,
            u=u,
        )

        x_filt = f_out["x_hist"]
        P_filt = f_out["P_hist"]
        x_pred = f_out["x_pred_hist"]
        P_pred = f_out["P_pred_hist"]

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
