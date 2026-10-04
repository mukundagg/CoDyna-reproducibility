# from dataclasses import dataclass
# from typing import Any, Callable, Dict, Optional

# import jax
# import jax.numpy as jnp
# from jax.tree_util import register_pytree_node_class

# from codyna.estimators.square_root_kalman import _sym
# from codyna.library.builder import ComponentLibrary


# @register_pytree_node_class
# @dataclass(frozen=True)
# class Decoder:
#     library: ComponentLibrary
#     kf: Any
#     H: jnp.ndarray
#     R: jnp.ndarray
#     B: Optional[jnp.ndarray] = None
#     jitter: float = 1e-12
#     qd_jitter: float = 1e-12
#     debug: bool = False
#     inject_state_history: bool = False

#     def tree_flatten(self):
#         children = (self.H, self.R, self.B, self.kf)
#         aux_data = {
#             "library": self.library,
#             "jitter": self.jitter,
#             "qd_jitter": self.qd_jitter,
#             "debug": self.debug,
#             "inject_state_history": self.inject_state_history,
#         }
#         return (children, aux_data)

#     @classmethod
#     def tree_unflatten(cls, aux_data, children):
#         H, R, B, kf = children
#         return cls(kf=kf, H=H, R=R, B=B, **aux_data)

#     def __post_init__(self):
#         if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1]:
#             raise ValueError("Observation noise R must be square (m, m).")

#     def forward(
#         self,
#         y: jnp.ndarray,
#         lmbdas: jnp.ndarray,
#         sigmas: jnp.ndarray,
#         cholesky_noise_factor: jnp.ndarray,
#         x0: Optional[jnp.ndarray] = None,
#         P0: Optional[jnp.ndarray] = None,
#         dt: Optional[float] = None,
#         return_prior: bool = False,
#         return_covs: bool = False,
#         return_nll_hist: bool = False,
#         u: Optional[jnp.ndarray] = None,
#         skip_first_predict: bool = False,
#         run_smoother: bool = False,
#     ):
#         # Force float64 to maintain gradient precision
#         y = jnp.asarray(y, dtype=jnp.float64)
#         actual_dt = self.library.dt if dt is None else dt

#         A, Qd = self.library.get_discretized_composition(
#             lmbdas=lmbdas,
#             sigmas=sigmas,
#             cholesky_noise_factor=cholesky_noise_factor,
#             dt=float(actual_dt),
#         )

#         # RESTORED FIX: Ensure symmetry AND explicitly add the stabilizing jitter
#         # to the full covariance matrices to prevent SVI gradient collapse.
#         Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
#         R_stable = (
#             _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter
#         )

#         valid_matrices = (
#             jnp.all(jnp.isfinite(R_stable))
#             & jnp.all(jnp.isfinite(Qd_stable))
#             & jnp.all(jnp.isfinite(A))
#         )

#         def _run_filter(_):
#             if run_smoother:
#                 return self.kf.smooth(
#                     A=A,
#                     Qd=Qd_stable,
#                     y=y,
#                     H=self.H,
#                     R=R_stable,
#                     x0=x0,
#                     P0=P0,
#                     skip_first_predict=skip_first_predict,
#                     inject_state_history=self.inject_state_history,
#                     B=self.B,
#                     u=u,
#                 )
#             else:
#                 return self.kf.filter_nll(
#                     A=A,
#                     Qd=Qd_stable,
#                     y=y,
#                     H=self.H,
#                     R=R_stable,
#                     x0=x0,
#                     P0=P0,
#                     return_pred_means=True,
#                     return_pred_covs=return_covs,
#                     return_pred=return_prior,
#                     return_nll_hist=return_nll_hist,
#                     jitter=self.jitter,
#                     inject_state_history=self.inject_state_history,
#                     B=self.B,
#                     u=u,
#                     skip_first_predict=skip_first_predict,
#                 )

#         def _fallback(_):
#             return self._generate_failure_output(
#                 y, A, return_covs, return_nll_hist, run_smoother
#             )

#         return jax.lax.cond(valid_matrices, _run_filter, _fallback, operand=None)

#     def spatial_forward(
#         self,
#         y_all: jnp.ndarray,           # (N_x, T, obs_dim)
#         lmbdas: jnp.ndarray,
#         sigmas: jnp.ndarray,
#         cholesky_noise_factor: jnp.ndarray,
#         x0_all: Optional[jnp.ndarray] = None,   # (N_x, state_dim, 1)
#         P0_all: Optional[jnp.ndarray] = None,   # (N_x, state_dim, state_dim)
#         dt: Optional[float] = None,
#         run_smoother: bool = False,
#     ) -> Dict:
#         """
#         Run the SpatialKalmanFilterSmoother over all N_x partitions jointly.
#         self.kf must be a SpatialKalmanFilterSmoother instance.

#         Returns dict with keys x_smooth / P_smooth  (N_x, T, state_dim, ...)
#         when run_smoother=True, or x_hist / P_hist otherwise.
#         """
#         y_all = jnp.asarray(y_all, dtype=jnp.float64)
#         actual_dt = self.library.dt if dt is None else dt

#         A, Qd = self.library.get_discretized_composition(
#             lmbdas=lmbdas,
#             sigmas=sigmas,
#             cholesky_noise_factor=cholesky_noise_factor,
#             dt=float(actual_dt),
#         )
#         Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
#         R_stable  = _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter

#         if run_smoother:
#             return self.kf.smooth(A, Qd_stable, y_all, self.H, R_stable, x0_all, P0_all)
#         return self.kf.filter(A, Qd_stable, y_all, self.H, R_stable, x0_all, P0_all)

#     def _generate_failure_output(
#         self, observations, transition_matrix, want_covs, want_nll_hist, run_smoother
#     ):
#         num_steps, state_dim = observations.shape[0], transition_matrix.shape[0]

#         output = {
#             "nll": jnp.array(1e9, dtype=observations.dtype),
#             "x_hist": jnp.zeros((num_steps, state_dim), dtype=observations.dtype),
#             "xT": jnp.zeros((state_dim, 1), dtype=observations.dtype),
#             "PT": jnp.zeros((state_dim, state_dim), dtype=observations.dtype),
#             "LT": jnp.zeros((state_dim, state_dim), dtype=observations.dtype),
#             "x_pred_hist": jnp.zeros((num_steps, state_dim), dtype=observations.dtype),
#             "P_pred_hist": jnp.zeros(
#                 (num_steps, state_dim, state_dim), dtype=observations.dtype
#             ),
#         }

#         if want_covs:
#             output["P_hist"] = jnp.full(
#                 (num_steps, state_dim, state_dim), 1e9, dtype=observations.dtype
#             )
#         if want_nll_hist:
#             output["nll_hist"] = jnp.full((num_steps,), 1e9, dtype=observations.dtype)

#         if run_smoother:
#             output["x_smooth"] = jnp.zeros(
#                 (num_steps, state_dim), dtype=observations.dtype
#             )
#             output["P_smooth"] = jnp.full(
#                 (num_steps, state_dim, state_dim), 1e9, dtype=observations.dtype
#             )

#         return output


from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

import jax
import jax.numpy as jnp
from jax.tree_util import register_pytree_node_class

from codyna.estimators.square_root_kalman import _sym
from codyna.library.builder import ComponentLibrary


@register_pytree_node_class
@dataclass(frozen=True)
class Decoder:
    library: ComponentLibrary
    kf: Any
    H: Optional[jnp.ndarray]
    R: jnp.ndarray
    B: Optional[jnp.ndarray] = None
    h: Optional[Callable] = None
    jitter: float = 1e-12
    qd_jitter: float = 1e-12
    debug: bool = False
    inject_state_history: bool = False

    def tree_flatten(self):
        children = (self.H, self.R, self.B, self.kf, self.h)
        aux_data = {
            "library": self.library,
            "jitter": self.jitter,
            "qd_jitter": self.qd_jitter,
            "debug": self.debug,
            "inject_state_history": self.inject_state_history,
        }
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        H, R, B, kf, h = children
        return cls(kf=kf, H=H, R=R, B=B, h=h, **aux_data)

    def __post_init__(self):
        if self.R.ndim != 2 or self.R.shape[0] != self.R.shape[1]:
            raise ValueError("Observation noise R must be square (m, m).")
        if self.H is None and self.h is None:
            raise ValueError("Decoder requires either a linear H or nonlinear h.")

    def forward(
        self,
        y: jnp.ndarray,
        lmbdas: jnp.ndarray,
        sigmas: jnp.ndarray,
        cholesky_noise_factor: jnp.ndarray,
        H_eff: Optional[jnp.ndarray] = None,
        h_eff: Optional[Callable] = None,
        x0: Optional[jnp.ndarray] = None,
        P0: Optional[jnp.ndarray] = None,
        dt: Optional[float] = None,
        return_prior: bool = False,
        return_covs: bool = False,
        return_nll_hist: bool = False,
        u: Optional[jnp.ndarray] = None,
        skip_first_predict: bool = False,
        run_smoother: bool = False,
    ):
        # Force float64 to maintain gradient precision
        y = jnp.asarray(y, dtype=jnp.float64)
        actual_dt = self.library.dt if dt is None else dt

        # Resolve which measurement operator to use.
        actual_H = self.H if H_eff is None else H_eff
        actual_h = self.h if h_eff is None else h_eff

        A, Qd = self.library.get_discretized_composition(
            lmbdas=lmbdas,
            sigmas=sigmas,
            cholesky_noise_factor=cholesky_noise_factor,
            dt=float(actual_dt),
        )

        # RESTORED FIX: Ensure symmetry AND explicitly add the stabilizing jitter
        # to the full covariance matrices to prevent SVI gradient collapse.
        Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
        R_stable = (
            _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter
        )

        valid_matrices = (
            jnp.all(jnp.isfinite(R_stable))
            & jnp.all(jnp.isfinite(Qd_stable))
            & jnp.all(jnp.isfinite(A))
        )

        def _run_filter(_):
            if actual_h is not None:
                if run_smoother:
                    return self.kf.smooth(
                        A=A,
                        Qd=Qd_stable,
                        y=y,
                        h=actual_h,
                        R=R_stable,
                        x0=x0,
                        P0=P0,
                        skip_first_predict=skip_first_predict,
                        inject_state_history=self.inject_state_history,
                        B=self.B,
                        u=u,
                    )
                return self.kf.filter_nll(
                    A=A,
                    Qd=Qd_stable,
                    y=y,
                    h=actual_h,
                    R=R_stable,
                    x0=x0,
                    P0=P0,
                    return_pred_means=True,
                    return_pred_covs=return_covs,
                    return_pred=return_prior,
                    return_nll_hist=return_nll_hist,
                    jitter=self.jitter,
                    inject_state_history=self.inject_state_history,
                    B=self.B,
                    u=u,
                    skip_first_predict=skip_first_predict,
                )

            if run_smoother:
                return self.kf.smooth(
                    A=A,
                    Qd=Qd_stable,
                    y=y,
                    H=actual_H,
                    R=R_stable,
                    x0=x0,
                    P0=P0,
                    skip_first_predict=skip_first_predict,
                    inject_state_history=self.inject_state_history,
                    B=self.B,
                    u=u,
                )
            else:
                return self.kf.filter_nll(
                    A=A,
                    Qd=Qd_stable,
                    y=y,
                    H=actual_H,
                    R=R_stable,
                    x0=x0,
                    P0=P0,
                    return_pred_means=True,
                    return_pred_covs=return_covs,
                    return_pred=return_prior,
                    return_nll_hist=return_nll_hist,
                    jitter=self.jitter,
                    inject_state_history=self.inject_state_history,
                    B=self.B,
                    u=u,
                    skip_first_predict=skip_first_predict,
                )

        def _fallback(_):
            return self._generate_failure_output(
                y, A, return_covs, return_nll_hist, run_smoother
            )

        return jax.lax.cond(valid_matrices, _run_filter, _fallback, operand=None)

    def forward_nll(
        self,
        y: jnp.ndarray,
        lmbdas: jnp.ndarray,
        sigmas: jnp.ndarray,
        cholesky_noise_factor: jnp.ndarray,
        H_eff: Optional[jnp.ndarray] = None,
        h_eff: Optional[Callable] = None,
        x0: Optional[jnp.ndarray] = None,
        P0: Optional[jnp.ndarray] = None,
        dt: Optional[float] = None,
        u: Optional[jnp.ndarray] = None,
        skip_first_predict: bool = False,
    ) -> Dict:
        """Run the filter likelihood path without materializing histories."""
        y = jnp.asarray(y, dtype=jnp.float64)
        actual_dt = self.library.dt if dt is None else dt
        actual_H = self.H if H_eff is None else H_eff
        actual_h = self.h if h_eff is None else h_eff

        A, Qd = self.library.get_discretized_composition(
            lmbdas=lmbdas,
            sigmas=sigmas,
            cholesky_noise_factor=cholesky_noise_factor,
            dt=float(actual_dt),
        )
        Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
        R_stable = (
            _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter
        )

        valid_matrices = (
            jnp.all(jnp.isfinite(R_stable))
            & jnp.all(jnp.isfinite(Qd_stable))
            & jnp.all(jnp.isfinite(A))
        )

        def _run_filter(_):
            return self.kf.filter_nll_only(
                A=A,
                Qd=Qd_stable,
                y=y,
                H=actual_H,
                h=actual_h,
                R=R_stable,
                x0=x0,
                P0=P0,
                skip_first_predict=skip_first_predict,
                inject_state_history=self.inject_state_history,
                B=self.B,
                u=u,
            )

        def _fallback(_):
            state_dim = A.shape[0]
            return {
                "nll": jnp.array(1e9, dtype=y.dtype),
                "xT": jnp.zeros((state_dim, 1), dtype=y.dtype),
                "PT": jnp.zeros((state_dim, state_dim), dtype=y.dtype),
                "LT": jnp.zeros((state_dim, state_dim), dtype=y.dtype),
            }

        return jax.lax.cond(valid_matrices, _run_filter, _fallback, operand=None)

    def spatial_forward(
        self,
        y_all: jnp.ndarray,  # (N_x, T, obs_dim)
        lmbdas: jnp.ndarray,
        sigmas: jnp.ndarray,
        cholesky_noise_factor: jnp.ndarray,
        H_eff: Optional[jnp.ndarray] = None,
        h_eff: Optional[Callable] = None,
        x0_all: Optional[jnp.ndarray] = None,  # (N_x, state_dim, 1)
        P0_all: Optional[jnp.ndarray] = None,  # (N_x, state_dim, state_dim)
        dt: Optional[float] = None,
        run_smoother: bool = False,
    ) -> Dict:
        """
        Run the SpatialKalmanFilterSmoother over all N_x partitions jointly.
        self.kf must be a SpatialKalmanFilterSmoother instance.

        Returns dict with keys x_smooth / P_smooth  (N_x, T, state_dim, ...)
        when run_smoother=True, or x_hist / P_hist otherwise.
        """
        y_all = jnp.asarray(y_all, dtype=jnp.float64)
        actual_dt = self.library.dt if dt is None else dt

        # Resolve which measurement operator to use.
        actual_H = self.H if H_eff is None else H_eff
        actual_h = self.h if h_eff is None else h_eff

        A, Qd = self.library.get_discretized_composition(
            lmbdas=lmbdas,
            sigmas=sigmas,
            cholesky_noise_factor=cholesky_noise_factor,
            dt=float(actual_dt),
        )
        Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
        R_stable = (
            _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter
        )

        if actual_h is not None:
            if run_smoother:
                return self.kf.smooth(
                    A=A,
                    Qd=Qd_stable,
                    y_all=y_all,
                    h=actual_h,
                    R=R_stable,
                    x0_all=x0_all,
                    P0_all=P0_all,
                )
            return self.kf.filter(
                A=A,
                Qd=Qd_stable,
                y_all=y_all,
                h=actual_h,
                R=R_stable,
                x0_all=x0_all,
                P0_all=P0_all,
            )

        if run_smoother:
            return self.kf.smooth(
                A=A,
                Qd=Qd_stable,
                y_all=y_all,
                H=actual_H,
                R=R_stable,
                x0_all=x0_all,
                P0_all=P0_all,
            )
        return self.kf.filter(
            A=A,
            Qd=Qd_stable,
            y_all=y_all,
            H=actual_H,
            R=R_stable,
            x0_all=x0_all,
            P0_all=P0_all,
        )

    def spatial_forward_nll(
        self,
        y_all: jnp.ndarray,
        lmbdas: jnp.ndarray,
        sigmas: jnp.ndarray,
        cholesky_noise_factor: jnp.ndarray,
        H_eff: Optional[jnp.ndarray] = None,
        h_eff: Optional[Callable] = None,
        x0_all: Optional[jnp.ndarray] = None,
        P0_all: Optional[jnp.ndarray] = None,
        dt: Optional[float] = None,
        run_smoother: bool = False,
    ) -> Dict:
        """Run the spatial filter likelihood path without materializing histories."""
        y_all = jnp.asarray(y_all, dtype=jnp.float64)
        actual_dt = self.library.dt if dt is None else dt
        actual_H = self.H if H_eff is None else H_eff
        actual_h = self.h if h_eff is None else h_eff

        A, Qd = self.library.get_discretized_composition(
            lmbdas=lmbdas,
            sigmas=sigmas,
            cholesky_noise_factor=cholesky_noise_factor,
            dt=float(actual_dt),
        )
        Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=Qd.dtype) * self.qd_jitter
        R_stable = (
            _sym(self.R) + jnp.eye(self.R.shape[-1], dtype=self.R.dtype) * self.jitter
        )

        valid_matrices = (
            jnp.all(jnp.isfinite(R_stable))
            & jnp.all(jnp.isfinite(Qd_stable))
            & jnp.all(jnp.isfinite(A))
        )

        def _run_filter(_):
            return self.kf.filter_nll_only(
                A=A,
                Qd=Qd_stable,
                y_all=y_all,
                H=actual_H,
                h=actual_h,
                R=R_stable,
                x0_all=x0_all,
                P0_all=P0_all,
            )

        def _fallback(_):
            num_x = y_all.shape[0]
            state_dim = A.shape[0]
            return {
                "nll": jnp.array(1e9, dtype=y_all.dtype),
                "xT": jnp.zeros((num_x, state_dim, 1), dtype=y_all.dtype),
                "LT": jnp.zeros((num_x, state_dim, state_dim), dtype=y_all.dtype),
            }

        return jax.lax.cond(valid_matrices, _run_filter, _fallback, operand=None)

    def _generate_failure_output(
        self, observations, transition_matrix, want_covs, want_nll_hist, run_smoother
    ):
        num_steps, state_dim = observations.shape[0], transition_matrix.shape[0]

        output = {
            "nll": jnp.array(1e9, dtype=observations.dtype),
            "x_hist": jnp.zeros((num_steps, state_dim), dtype=observations.dtype),
            "xT": jnp.zeros((state_dim, 1), dtype=observations.dtype),
            "PT": jnp.zeros((state_dim, state_dim), dtype=observations.dtype),
            "LT": jnp.zeros((state_dim, state_dim), dtype=observations.dtype),
            "x_pred_hist": jnp.zeros((num_steps, state_dim), dtype=observations.dtype),
            "P_pred_hist": jnp.zeros(
                (num_steps, state_dim, state_dim), dtype=observations.dtype
            ),
        }

        if want_covs:
            output["P_hist"] = jnp.full(
                (num_steps, state_dim, state_dim), 1e9, dtype=observations.dtype
            )
        if want_nll_hist:
            output["nll_hist"] = jnp.full((num_steps,), 1e9, dtype=observations.dtype)

        if run_smoother:
            output["x_smooth"] = jnp.zeros(
                (num_steps, state_dim), dtype=observations.dtype
            )
            output["P_smooth"] = jnp.full(
                (num_steps, state_dim, state_dim), 1e9, dtype=observations.dtype
            )

        return output
