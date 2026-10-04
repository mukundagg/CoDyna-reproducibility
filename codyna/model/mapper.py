from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Callable, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.signal import savgol_filter

from codyna.model.map import Mapper, MapperConfig, bayesian_linear_refit

jax.config.update("jax_enable_x64", True)


def _build_library(X: np.ndarray, features) -> jnp.ndarray:
    """Evaluate library matrix Θ ∈ ℝ^{N × M}.

    features is either a list of numpy callables (kernel basis)
    or a jnp integer exponent matrix (polynomial fallback).
    """
    if isinstance(features, list):
        X_np = np.asarray(X)
        with np.errstate(invalid="ignore", divide="ignore"):
            cols = [
                np.broadcast_to(np.atleast_1d(fn(*X_np.T)), (len(X_np),))
                for fn in features
            ]
        Theta = np.where(np.isfinite(np.column_stack(cols)), np.column_stack(cols), 0.0)
        return jnp.array(Theta)
    return jnp.prod(X[:, None, :] ** features[None, :, :], axis=-1)


@dataclass(frozen=True)
class BurgersCoefficientRefit:
    """Identification-only posterior refit for the selected Burgers product."""

    mean: float
    variance: float
    smooth_threshold: float
    n_selected: int
    selected_fraction: float
    weighted_residual_scale: float


def refit_burgers_mapper_coefficient(
    mean: np.ndarray,
    cov: np.ndarray,
    stitched_ux: np.ndarray,
    central_ux: np.ndarray,
    *,
    u_index: int = 0,
    eta_index: int = 3,
    smooth_threshold: float = 0.1,
    prior_precision: float = 1e-6,
) -> BurgersCoefficientRefit:
    """Refit ``eta = theta * u * ux`` on smooth identification sites.

    The symbolic mapper still selects the active product term.  This scalar
    conjugate refit then uses the stitched derivative actually supplied by the
    spatial injection.  Points where the central and TVD slopes disagree are
    excluded because the pointwise product is not the appropriate numerical
    representation at a shock; prognosis handles those points conservatively.
    No truth coefficient or prognosis data enter this calculation.
    """
    mean = np.asarray(mean, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    stitched_ux = np.asarray(stitched_ux, dtype=np.float64)
    central_ux = np.asarray(central_ux, dtype=np.float64)
    expected = mean.shape[:-1]
    if mean.ndim < 2 or cov.shape != (*mean.shape, mean.shape[-1]):
        raise ValueError(
            "mean/cov must have shapes (..., state) and (..., state, state)"
        )
    if stitched_ux.shape != expected or central_ux.shape != expected:
        raise ValueError("stitched_ux and central_ux must match mean.shape[:-1]")
    if not 0.0 < smooth_threshold <= 1.0:
        raise ValueError("smooth_threshold must lie in (0, 1]")

    tvd_ux = 2.0 * stitched_ux - central_ux
    disagreement = np.abs(tvd_ux - central_ux) / (
        np.abs(tvd_ux) + np.abs(central_ux) + 1e-8
    )
    finite = (
        np.isfinite(mean[..., u_index])
        & np.isfinite(mean[..., eta_index])
        & np.isfinite(stitched_ux)
        & np.isfinite(cov[..., eta_index, eta_index])
    )
    mask = finite & (disagreement <= float(smooth_threshold))
    n_selected = int(np.count_nonzero(mask))
    if n_selected < 2:
        raise ValueError("too few smooth Burgers samples for coefficient refit")

    feature = (mean[..., u_index] * stitched_ux)[mask]
    target = mean[..., eta_index][mask]
    weights = 1.0 / np.maximum(cov[..., eta_index, eta_index][mask], 1e-12)
    theta0, _ = bayesian_linear_refit(
        feature[:, None],
        target,
        weights=weights,
        prior_precision=prior_precision,
        sigma2_eps=1.0,
    )
    target_scale = max(float(np.std(target)), 1e-12)
    residual = target - float(theta0[0]) * feature
    weighted_residual_scale = max(
        float(np.average((residual / target_scale) ** 2, weights=weights)), 1e-12
    )
    theta, theta_cov = bayesian_linear_refit(
        feature[:, None],
        target,
        weights=weights,
        prior_precision=prior_precision,
        sigma2_eps=weighted_residual_scale,
    )
    return BurgersCoefficientRefit(
        mean=float(theta[0]),
        variance=max(float(theta_cov[0, 0]), 1e-16),
        smooth_threshold=float(smooth_threshold),
        n_selected=n_selected,
        selected_fraction=float(n_selected / mask.size),
        weighted_residual_scale=weighted_residual_scale,
    )


def apply_scalar_mapper_refit(
    result: "MapperResult", refit: BurgersCoefficientRefit
) -> "MapperResult":
    """Replace the sole selected coefficient posterior consistently in-place."""
    active = np.flatnonzero(np.asarray(result.active_mask, dtype=bool))
    if active.size != 1:
        raise ValueError("scalar mapper refit requires exactly one selected term")
    index = int(active[0])
    result.mu[index] = refit.mean
    result.Sigma[index, :] = 0.0
    result.Sigma[:, index] = 0.0
    result.Sigma[index, index] = refit.variance

    closure_index = int(result.known_dim)
    if result.joint_coef_mean is not None:
        result.joint_coef_mean[closure_index] = refit.mean
    if result.joint_coef_cov is not None:
        result.joint_coef_cov[closure_index, :] = 0.0
        result.joint_coef_cov[:, closure_index] = 0.0
        result.joint_coef_cov[closure_index, closure_index] = refit.variance
    if result.mapper is not None and result.mapper.result is not None:
        internal = result.mapper.result
        internal.coef_mean[closure_index] = refit.mean
        if internal.coef_cov is not None:
            internal.coef_cov[closure_index, :] = 0.0
            internal.coef_cov[:, closure_index] = 0.0
            internal.coef_cov[closure_index, closure_index] = refit.variance
    return result


@dataclass
class MapperResult:
    mu: np.ndarray
    Sigma: np.ndarray
    active_mask: np.ndarray
    alpha_prec: np.ndarray
    lib_names: List[str]
    exponents: Optional[np.ndarray]  # None when kernel basis used
    state_indices: List[int]
    term_fns_np: Optional[List[Callable]] = field(default=None, repr=False)
    term_fns_jax: Optional[List[Callable]] = field(default=None, repr=False)
    dt: float = 1.0
    derivative_method: str = "fd"
    savgol_window: int = 11
    savgol_polyorder: int = 3
    mapper: Optional[Mapper] = field(default=None, repr=False)
    selected_model_kind: str = "primitive"
    known_mu: np.ndarray = field(default_factory=lambda: np.zeros(0))
    known_dim: int = 0
    joint_coef_mean: Optional[np.ndarray] = None
    joint_coef_cov: Optional[np.ndarray] = None
    alpha_mu_next: Optional[np.ndarray] = None

    @property
    def active_names(self) -> List[str]:
        return [n for n, a in zip(self.lib_names, self.active_mask) if a]

    @property
    def active_weights(self) -> np.ndarray:
        return self.mu[self.active_mask]

    @property
    def active_variances(self) -> np.ndarray:
        return np.diag(self.Sigma)[self.active_mask]

    @property
    def known_Sigma(self) -> np.ndarray:
        if self.known_dim <= 0:
            return np.zeros((0, 0), dtype=np.float64)
        if self.joint_coef_cov is None:
            return np.zeros((self.known_dim, self.known_dim), dtype=np.float64)
        cov = np.asarray(self.joint_coef_cov, dtype=np.float64)
        return cov[: self.known_dim, : self.known_dim]

    def predict(
        self,
        X_state: np.ndarray,
        include_noise: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        scalar = X_state.ndim == 1
        if scalar:
            X_state = X_state[None, :]

        X_feat = X_state[..., self.state_indices]

        n_feat_base = len(self.state_indices)
        n_feat_total = (
            self.exponents.shape[1] if self.exponents is not None else n_feat_base
        )
        if n_feat_total > n_feat_base:
            n_orders = n_feat_total // n_feat_base - 1
            cols = [X_feat]
            for _ in range(n_orders):
                prev = cols[-1]
                if self.derivative_method == "savgol":
                    T = prev.shape[0]
                    win = min(self.savgol_window, T if T % 2 == 1 else T - 1)
                    win = max(win, self.savgol_polyorder + 2)
                    if win % 2 == 0:
                        win += 1
                    dX = savgol_filter(
                        prev,
                        window_length=win,
                        polyorder=self.savgol_polyorder,
                        deriv=1,
                        delta=self.dt,
                        axis=0,
                    )
                else:
                    dX = np.array(jnp.gradient(jnp.array(prev), self.dt, axis=0))
                cols.append(dX)
            X_feat = np.concatenate(cols, axis=-1)

        if self.mapper is not None:
            X_flat = X_feat.reshape(-1, X_feat.shape[-1])
            phi_known = (
                np.zeros((X_flat.shape[0], self.known_dim), dtype=np.float64)
                if self.known_dim
                else None
            )
            pred = self.mapper.predict(
                X_flat,
                Phi_known=phi_known,
                include_homoscedastic_mapper_noise=include_noise,
                return_components=True,
            )
            eta_mean = pred.mean.reshape(X_feat.shape[:-1])
            eta_var_src = pred.total_var if include_noise else pred.epistemic_var
            eta_var = eta_var_src.reshape(X_feat.shape[:-1])
            return (eta_mean[0], eta_var[0]) if scalar else (eta_mean, eta_var)

        features = (
            self.term_fns_np
            if self.term_fns_np is not None
            else jnp.array(self.exponents, dtype=jnp.int32)
        )
        Theta = np.array(_build_library(X_feat.reshape(-1, X_feat.shape[-1]), features))
        Theta = Theta.reshape(*X_feat.shape[:-1], -1)
        eta_mean = Theta @ self.mu
        eta_var = np.sum((Theta @ self.Sigma) * Theta, axis=-1)
        return (eta_mean[0], eta_var[0]) if scalar else (eta_mean, eta_var)


@dataclass(init=False)
class MappingModel:
    state_indices: List[int]
    eta_index: int
    degree: int = 5
    min_degree: int = 0
    use_kernel_basis: bool = True  # retained for API compat; map.py always uses poly

    k_target: int = 1
    final_k_target: Optional[int] = None
    epochs: int = 12000
    lr: float = 3e-3
    lr_lam: float = 2e-4
    lam_init: float = 1e-3
    lam_max: float = 0.3
    dual_update_every: int = 100
    warmup_epochs: int = 2000
    train_threshold: float = 0.05
    eval_threshold: float = 0.6
    ema_alpha: float = 0.05
    seed: int = 42

    prior_sigma0: float = 10.0
    use_soft_mask: bool = True

    use_derivatives: bool = False
    derivative_order: int = 1
    dt: float = 1.0
    derivative_method: str = "fd"
    savgol_window: int = 11
    savgol_polyorder: int = 3

    product_terms_enabled: str = "auto"
    validation_split: str = "tail"
    mapper_mode: str = "auto"
    kan_candidates: int = 10
    kan_width: int = 24
    orthogonalize_products: bool = True
    show_progress: bool = False

    def __init__(
        self,
        state_indices: List[int],
        eta_index: int,
        degree: int = 5,
        min_degree: int = 0,
        use_kernel_basis: bool = True,
        k_target: int = 1,
        final_k_target: Optional[int] = None,
        epochs: int = 12000,
        lr: float = 3e-3,
        lr_lam: float = 2e-4,
        lam_init: float = 1e-3,
        lam_max: float = 0.3,
        dual_update_every: int = 100,
        warmup_epochs: int = 2000,
        train_threshold: float = 0.05,
        eval_threshold: float = 0.6,
        ema_alpha: float = 0.05,
        seed: int = 42,
        prior_sigma0: float = 10.0,
        use_soft_mask: bool = True,
        use_derivatives: bool = False,
        derivative_order: int = 1,
        dt: float = 1.0,
        derivative_method: str = "fd",
        savgol_window: int = 11,
        savgol_polyorder: int = 3,
        product_terms_enabled: str = "auto",
        validation_split: str = "tail",
        mapper_mode: str = "auto",
        kan_candidates: int = 10,
        kan_width: int = 24,
        orthogonalize_products: bool = True,
        show_progress: bool = False,
        **kwargs,
    ):
        self.state_indices = list(state_indices)
        self.eta_index = int(eta_index)
        self.degree = int(degree)
        self.min_degree = int(min_degree)
        self.use_kernel_basis = bool(use_kernel_basis)
        self.k_target = int(k_target)
        self.final_k_target = final_k_target
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.lr_lam = float(lr_lam)
        self.lam_init = float(lam_init)
        self.lam_max = float(lam_max)
        self.dual_update_every = int(dual_update_every)
        self.warmup_epochs = int(warmup_epochs)
        self.train_threshold = float(train_threshold)
        self.eval_threshold = float(eval_threshold)
        self.ema_alpha = float(ema_alpha)
        self.seed = int(seed)
        self.prior_sigma0 = float(prior_sigma0)
        self.use_soft_mask = bool(use_soft_mask)
        self.use_derivatives = bool(use_derivatives)
        self.derivative_order = int(derivative_order)
        self.dt = float(dt)
        self.derivative_method = derivative_method
        self.savgol_window = int(savgol_window)
        self.savgol_polyorder = int(savgol_polyorder)
        self.product_terms_enabled = product_terms_enabled
        self.validation_split = validation_split
        self.mapper_mode = mapper_mode
        self.kan_candidates = int(kan_candidates)
        self.kan_width = int(kan_width)
        self.orthogonalize_products = bool(orthogonalize_products)
        self.show_progress = bool(show_progress)
        self.extra_kwargs = dict(kwargs)
        if self.final_k_target is not None:
            self.k_target = int(self.final_k_target)

    @staticmethod
    def _kind(method: str) -> str:
        if method.endswith("kan_products"):
            return "products"
        if method.endswith("kan"):
            return "composition"
        return "primitive"

    @staticmethod
    def _display_name(name: str) -> str:
        replacements = {"x": "q", "y": "v", "z": "z", "u": "u", "v": "a", "w": "b"}
        pattern = (
            r"(?<![A-Za-z])("
            + "|".join(re.escape(k) for k in replacements)
            + r")(?![A-Za-z])"
        )
        out = re.sub(pattern, lambda m: replacements[m.group(1)], name)
        if "*" in out and "(" not in out:
            return "*".join(f"({part})" for part in out.split("*"))
        return out

    def _config(self) -> MapperConfig:
        use_products = self.product_terms_enabled != "never"
        selector_good_nrmse = 0.05
        if self.mapper_mode == "primitive":
            # A primitive-only symbolic library is required by downstream
            # polynomial evaluation (for example Allen--Cahn's cubic law).
            # An infinite acceptance threshold prevents the automatic KAN
            # fallback while retaining validation-based selection among the
            # requested polynomial sparsity levels.
            selector_good_nrmse = float("inf")
            use_products = False
        if self.product_terms_enabled == "always" or self.mapper_mode == "composition":
            selector_good_nrmse = -1.0
        return MapperConfig(
            degree=max(self.degree, 2)
            if self.product_terms_enabled == "always"
            else self.degree,
            min_degree=self.min_degree,
            steps=self.epochs,
            primitive_lr=self.lr,
            lr=self.lr,
            seed=self.seed,
            primitive_ks=(self.k_target,),
            final_k_target=self.k_target,
            train_threshold=self.train_threshold,
            strict_topk=True,
            use_products=use_products,
            selector_split=self.validation_split,
            selector_good_nrmse=selector_good_nrmse,
            kan_candidates=self.kan_candidates,
            width=self.kan_width,
            show_progress=self.show_progress,
        )

    def _differentiate(self, X: np.ndarray) -> np.ndarray:
        if self.derivative_method == "savgol":
            T = X.shape[-2]
            win = min(self.savgol_window, T if T % 2 == 1 else T - 1)
            win = max(win, self.savgol_polyorder + 2)
            if win % 2 == 0:
                win += 1
            return savgol_filter(
                X,
                window_length=win,
                polyorder=self.savgol_polyorder,
                deriv=1,
                delta=self.dt,
                axis=-2,
            )
        else:
            return np.array(jnp.gradient(jnp.array(X), self.dt, axis=-2))

    def _fit_single(
        self,
        X: np.ndarray,
        eta_hat: np.ndarray,
        B_diag: np.ndarray,
        Phi: Optional[np.ndarray] = None,
    ) -> MapperResult:
        cfg = self._config()
        m = Mapper(
            X_train=X,
            y_train=eta_hat,
            Phi_train=Phi,
            weights_train=B_diag,
            config=cfg,
        )
        m.fit()
        r = m.result

        lib_names = [self._display_name(n) for n in r.library.names]
        M = len(lib_names)
        sel = r.selected_indices
        known_dim = r.known_dim

        mu_full = np.zeros(M)
        mu_full[sel] = r.coef_mean[known_dim:]

        Sigma_full = np.zeros((M, M))
        if r.coef_cov is not None:
            Sigma_full[np.ix_(sel, sel)] = r.coef_cov[known_dim:, known_dim:]

        active_mask = np.zeros(M, dtype=bool)
        active_mask[sel] = True

        exponents = r.basis.exponents if M == len(r.basis.names) else None

        return MapperResult(
            mu=mu_full,
            Sigma=Sigma_full,
            active_mask=active_mask,
            alpha_prec=active_mask.astype(float),
            lib_names=lib_names,
            exponents=exponents,
            state_indices=self.state_indices,
            term_fns_np=None,
            term_fns_jax=None,
            dt=self.dt,
            derivative_method=self.derivative_method,
            savgol_window=self.savgol_window,
            savgol_polyorder=self.savgol_polyorder,
            mapper=m,
            selected_model_kind=(
                "products"
                if self.product_terms_enabled == "always"
                and any("*" in lib_names[i] for i in sel)
                else self._kind(r.method)
            ),
            known_mu=np.array(r.mu, dtype=np.float64),
            known_dim=known_dim,
            joint_coef_mean=np.array(r.coef_mean, dtype=np.float64),
            joint_coef_cov=(
                None if r.coef_cov is None else np.array(r.coef_cov, dtype=np.float64)
            ),
        )

    def fit(self, prediction, per_partition=False):
        mean = np.array(prediction.mean)
        cov = np.array(prediction.cov)
        P, T, _ = mean.shape

        eta_all = mean[:, :, self.eta_index]
        X_all = mean[:, :, self.state_indices]

        if self.use_derivatives:
            cols = [X_all]
            for _ in range(self.derivative_order):
                cols.append(self._differentiate(cols[-1]))
            X_all = np.concatenate(cols, axis=-1)

        if cov.ndim == 4:
            sigma2_all = np.maximum(cov[:, :, self.eta_index, self.eta_index], 1e-12)
        else:
            sigma2_all = np.maximum(cov[:, :, self.eta_index], 1e-12)

        B_all = 1.0 / sigma2_all
        n_feat_total = X_all.shape[-1]

        if per_partition:
            return [self._fit_single(X_all[p], eta_all[p], B_all[p]) for p in range(P)]

        X_pool = X_all.reshape(P * T, n_feat_total)
        eta_pool = eta_all.reshape(P * T)
        B_pool = B_all.reshape(P * T)
        return [self._fit_single(X_pool, eta_pool, B_pool)] * P

    def fit_partitioned(
        self,
        prediction,
        phi_fn: Callable,
        mu0=None,
        phi_names=None,
        per_partition=False,
        **kwargs,
    ):
        mean = np.array(prediction.mean)
        cov = np.array(prediction.cov)
        P, T, _ = mean.shape

        eta_all = mean[:, :, self.eta_index]
        X_all = mean[:, :, self.state_indices]
        Phi_all = np.array(phi_fn(mean), dtype=np.float64)
        if Phi_all.ndim == 2:
            Phi_all = Phi_all[..., None]

        if self.use_derivatives:
            cols = [X_all]
            for _ in range(self.derivative_order):
                cols.append(self._differentiate(cols[-1]))
            X_all = np.concatenate(cols, axis=-1)

        if cov.ndim == 4:
            sigma2_all = np.maximum(cov[:, :, self.eta_index, self.eta_index], 1e-12)
        else:
            sigma2_all = np.maximum(cov[:, :, self.eta_index], 1e-12)
        B_all = 1.0 / sigma2_all

        if per_partition:
            return [
                self._fit_single(X_all[p], eta_all[p], B_all[p], Phi_all[p])
                for p in range(P)
            ]

        result = self._fit_single(
            X_all.reshape(P * T, X_all.shape[-1]),
            eta_all.reshape(P * T),
            B_all.reshape(P * T),
            Phi_all.reshape(P * T, Phi_all.shape[-1]),
        )
        return [result] * P

    @staticmethod
    def _activation_jax(z, act_id: int):
        if act_id == 0:
            return z
        if act_id == 1:
            return z**2
        if act_id == 2:
            return z**3
        if act_id == 3:
            return jnp.sin(z)
        if act_id == 4:
            return jnp.cos(z)
        if act_id == 5:
            return jnp.tanh(z)
        return jnp.exp(jnp.clip(z, -6.0, 6.0))

    @classmethod
    def _term_value_jax(cls, term, Theta):
        if hasattr(term, "index"):
            return Theta[..., int(term.index)]
        if hasattr(term, "left") and hasattr(term, "right"):
            return cls._term_value_jax(term.left, Theta) * cls._term_value_jax(
                term.right, Theta
            )
        Xn = (Theta - jnp.asarray(term.theta_mu, dtype=jnp.float64)) / jnp.asarray(
            term.theta_sd, dtype=jnp.float64
        )
        z = jnp.sum(Xn * jnp.asarray(term.a, dtype=jnp.float64), axis=-1) + float(
            term.bias
        )
        return float(term.c) * cls._activation_jax(z, int(term.act_id))

    @classmethod
    def _selected_phi_jax(cls, result: MapperResult, features):
        if result.mapper is None or result.mapper.result is None:
            mask = np.array(result.active_mask)
            exp_j = jnp.asarray(result.exponents[mask], dtype=jnp.int32)
            return jnp.prod(features[..., None, :] ** exp_j, axis=-1)

        fit_result = result.mapper.result
        exponents = jnp.asarray(fit_result.basis.exponents, dtype=jnp.int32)
        Theta = jnp.prod(features[..., None, :] ** exponents, axis=-1)
        terms = fit_result.library.terms
        cols = [
            cls._term_value_jax(terms[int(i)], Theta)
            for i in fit_result.selected_indices
        ]
        return (
            jnp.stack(cols, axis=-1) if cols else jnp.zeros((*features.shape[:-1], 0))
        )

    @classmethod
    def _closure_stats_jax(cls, result: MapperResult, features):
        phi = cls._selected_phi_jax(result, features)
        mask = np.array(result.active_mask)
        mu_j = jnp.asarray(result.mu[mask], dtype=jnp.float64)
        Sig_j = jnp.asarray(result.Sigma[np.ix_(mask, mask)], dtype=jnp.float64)
        eta_mean = phi @ mu_j
        epistemic_var = jnp.einsum("...i,ij,...j->...", phi, Sig_j, phi)
        return eta_mean, epistemic_var

    @classmethod
    def _partitioned_stats_jax(cls, result: MapperResult, features, Phi):
        closure_phi = cls._selected_phi_jax(result, features)
        known_mu = jnp.asarray(result.known_mu, dtype=jnp.float64)
        mask = np.array(result.active_mask)
        closure_mu = jnp.asarray(result.mu[mask], dtype=jnp.float64)

        if result.joint_coef_mean is not None:
            joint_mean = jnp.asarray(result.joint_coef_mean, dtype=jnp.float64)
            joint_features = jnp.concatenate([Phi, closure_phi], axis=-1)
            eta_mean = joint_features @ joint_mean
        else:
            eta_mean = Phi @ known_mu + closure_phi @ closure_mu

        if result.joint_coef_cov is not None:
            joint_features = jnp.concatenate([Phi, closure_phi], axis=-1)
            joint_cov = jnp.asarray(result.joint_coef_cov, dtype=jnp.float64)
            epistemic_var = jnp.einsum(
                "...i,ij,...j->...", joint_features, joint_cov, joint_features
            )
            epistemic_var = jnp.maximum(epistemic_var, 0.0)
        else:
            Sig_j = jnp.asarray(result.Sigma[np.ix_(mask, mask)], dtype=jnp.float64)
            epistemic_var = jnp.einsum(
                "...i,ij,...j->...", closure_phi, Sig_j, closure_phi
            )
        return eta_mean, epistemic_var

    def get_injection_fn(
        self,
        result: MapperResult,
        eta_obs_channel,
        R_base: jnp.ndarray,
    ) -> Callable:
        R_j = jnp.array(R_base, dtype=jnp.float64)
        state_idx = jnp.array(result.state_indices, dtype=jnp.int32)

        channels = (
            (int(eta_obs_channel),)
            if isinstance(eta_obs_channel, int)
            else tuple(int(ch) for ch in eta_obs_channel)
        )

        def injection_fn(y_t, x_pred, t, u_t):
            x_anc = jax.lax.stop_gradient(x_pred)
            if x_anc.ndim > 1 and x_anc.shape[-1] == 1:
                x_anc = jnp.squeeze(x_anc, axis=-1)

            features = x_anc[..., state_idx]
            eta_mean, epistemic_var = self._closure_stats_jax(result, features)

            y_out = y_t
            R_eff = R_j
            for ch in channels:
                if y_out.ndim >= 2 and y_out.shape[-1] == 1:
                    y_out = y_out.at[..., ch, 0].set(eta_mean)
                else:
                    y_out = y_out.at[..., ch].set(eta_mean)
                R_eff = R_eff.at[..., ch, ch].set(epistemic_var)

            return y_out, R_eff

        return injection_fn

    def get_partitioned_injection_fn(
        self,
        result: MapperResult,
        phi_fn: Callable,
        eta_obs_channel,
        R_base: jnp.ndarray,
    ) -> Callable:
        R_j = jnp.array(R_base, dtype=jnp.float64)
        state_idx = jnp.array(result.state_indices, dtype=jnp.int32)
        channels = (
            (int(eta_obs_channel),)
            if isinstance(eta_obs_channel, int)
            else tuple(int(ch) for ch in eta_obs_channel)
        )

        def injection_fn(y_t, x_pred, t, u_t):
            x_anc = jax.lax.stop_gradient(x_pred)
            if x_anc.ndim > 1 and x_anc.shape[-1] == 1:
                x_anc = jnp.squeeze(x_anc, axis=-1)

            features = x_anc[..., state_idx]
            Phi = jnp.asarray(phi_fn(x_anc), dtype=jnp.float64)
            eta_mean, epistemic_var = self._partitioned_stats_jax(result, features, Phi)

            y_out = y_t
            R_eff = R_j
            for ch in channels:
                if y_out.ndim >= 2 and y_out.shape[-1] == 1:
                    y_out = y_out.at[..., ch, 0].set(eta_mean)
                else:
                    y_out = y_out.at[..., ch].set(eta_mean)
                R_eff = R_eff.at[..., ch, ch].set(epistemic_var)
            return y_out, R_eff

        return injection_fn

    def combine_partitioned_injection_fns(
        self,
        results: List[MapperResult],
        phi_fn: Callable,
        eta_obs_channels,
        R_base: jnp.ndarray,
    ) -> Callable:
        channels = (
            [int(eta_obs_channels)] * len(results)
            if isinstance(eta_obs_channels, int)
            else list(eta_obs_channels)
        )
        injectors = [
            self.get_partitioned_injection_fn(r, phi_fn, ch, R_base)
            for r, ch in zip(results, channels)
        ]

        def combined_inject_fn(y_t, x_pred, t, u_t):
            y_out = y_t
            R_eff = jnp.asarray(R_base, dtype=jnp.float64)
            for inject in injectors:
                y_out, R_eff = inject(y_out, x_pred, t, u_t)
            return y_out, R_eff

        return combined_inject_fn

    @staticmethod
    def combine_injection_fns(
        results: List[MapperResult],
        eta_obs_channels,
        R_base: jnp.ndarray,
    ) -> Callable:
        latents = []
        for r, ch_spec in zip(results, eta_obs_channels):
            channels = (
                (int(ch_spec),)
                if isinstance(ch_spec, int)
                else tuple(int(ch) for ch in ch_spec)
            )
            latents.append(
                {
                    "result": r,
                    "state_idx": jnp.array(r.state_indices, dtype=jnp.int32),
                    "channels": channels,
                }
            )

        R_j = jnp.array(R_base, dtype=jnp.float64)

        def combined_inject_fn(y_t, x_pred, t, u_t):
            x_anc = jax.lax.stop_gradient(x_pred)
            if x_anc.ndim > 1 and x_anc.shape[-1] == 1:
                x_anc = jnp.squeeze(x_anc, axis=-1)

            y_out = y_t
            R_eff = R_j
            for l in latents:
                features = x_anc[..., l["state_idx"]]
                eta_mean, epistemic_var = MappingModel._closure_stats_jax(
                    l["result"], features
                )
                for ch in l["channels"]:
                    if y_out.ndim >= 2 and y_out.shape[-1] == 1:
                        y_out = y_out.at[..., ch, 0].set(eta_mean)
                    else:
                        y_out = y_out.at[..., ch].set(eta_mean)
                    R_eff = R_eff.at[..., ch, ch].set(epistemic_var)

            return y_out, R_eff

        return combined_inject_fn
