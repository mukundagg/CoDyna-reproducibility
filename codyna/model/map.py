from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations_with_replacement
from typing import Literal, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import optax

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional for non-notebook runs.
    tqdm = None

jax.config.update("jax_enable_x64", True)

try:
    import optuna
except Exception:
    optuna = None


# ============================================================
# Basic utilities
# ============================================================

ArrayLike = np.ndarray | jnp.ndarray

ACTIVATIONS = ("identity", "square", "cube", "sin", "cos", "tanh", "exp")


def as_np(x: ArrayLike, *, dtype=np.float64) -> np.ndarray:
    return np.asarray(x, dtype=dtype)


def nrmse(pred: ArrayLike, true: ArrayLike, eps: float = 1e-12) -> float:
    pred = as_np(pred).reshape(-1)
    true = as_np(true).reshape(-1)
    return float(np.sqrt(np.mean((pred - true) ** 2)) / max(float(np.std(true)), eps))


def train_val_split(
    n: int,
    *,
    seed: int = 0,
    val_frac: float = 0.25,
    strategy: Literal["tail", "random"] = "tail",
) -> tuple[np.ndarray, np.ndarray]:
    if n < 2:
        raise ValueError("Need at least two samples.")

    n_val = int(np.clip(round(val_frac * n), 1, max(1, n // 2)))

    if strategy == "tail":
        split = n - n_val
        return np.arange(split), np.arange(split, n)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    return idx[n_val:], idx[:n_val]


def ridge_fit(
    Phi: ArrayLike,
    y: ArrayLike,
    *,
    ridge: float | np.ndarray = 1e-6,
    weights: ArrayLike | None = None,
) -> np.ndarray:
    """
    Stable weighted ridge:

        argmin_c sum_k weights_k (y_k - Phi_k c)^2 + c^T Lambda c.

    weights are precisions. In CoDyna, weights are usually

        b_k = 1 / (Sigma_eta,k + eps).

    """
    Phi = as_np(Phi)
    y = as_np(y).reshape(-1)

    if Phi.ndim != 2:
        raise ValueError("Phi must be 2D.")
    if Phi.shape[0] != y.shape[0]:
        raise ValueError("Phi and y have incompatible shapes.")
    if Phi.shape[1] == 0:
        return np.zeros(0, dtype=np.float64)

    col_scale = np.maximum(np.max(np.abs(Phi), axis=0), 1e-12)
    y_scale = max(float(np.std(y)), 1e-12)

    X = Phi / col_scale[None, :]
    Y = y / y_scale

    if weights is None:
        A = np.einsum("ni,nj->ij", X, X)
        b = np.einsum("ni,n->i", X, Y)
    else:
        w = as_np(weights).reshape(-1)
        w = np.maximum(w, 1e-12)
        w = w / max(float(np.mean(w)), 1e-12)
        A = np.einsum("ni,nj,n->ij", X, X, w)
        b = np.einsum("ni,n,n->i", X, Y, w)

    ridge = np.asarray(ridge, dtype=np.float64)
    if ridge.ndim == 0:
        penalty = float(ridge) * np.eye(X.shape[1])
    else:
        ridge = ridge.reshape(-1)
        if len(ridge) != X.shape[1]:
            raise ValueError("ridge vector must match number of columns.")
        penalty = np.diag(ridge)

    coef_scaled = np.linalg.solve(A + penalty, b)
    coef = coef_scaled * y_scale / col_scale
    return coef


def ridge_predict(Phi: ArrayLike, coef: ArrayLike) -> np.ndarray:
    Phi = as_np(Phi)
    coef = as_np(coef).reshape(-1)
    return np.einsum("ni,i->n", Phi, coef)


def bayesian_linear_refit(
    J: ArrayLike,
    y: ArrayLike,
    *,
    weights: ArrayLike | None = None,
    prior_precision: float | np.ndarray = 1e-6,
    prior_mean: ArrayLike | None = None,
    sigma2_eps: float = 1.0,
    normalize: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bayesian conjugate refit:

        y | theta ~ N(J theta, sigma2_eps B^{-1})
        theta ~ N(m0, Lambda^{-1})

    where B = diag(weights).

    Posterior:

        Sigma_theta = (Lambda + sigma2_eps^{-1} J^T B J)^{-1}

        m_theta = Sigma_theta(
            Lambda m0 + sigma2_eps^{-1} J^T B y
        )

    Returns physical-scale posterior mean and covariance.
    """
    J = as_np(J)
    y = as_np(y).reshape(-1)

    if J.ndim != 2:
        raise ValueError("J must be 2D.")
    if J.shape[0] != y.shape[0]:
        raise ValueError("J and y have incompatible shapes.")

    p = J.shape[1]
    if p == 0:
        return np.zeros(0), np.zeros((0, 0))

    if prior_mean is None:
        m0 = np.zeros(p)
    else:
        m0 = as_np(prior_mean).reshape(-1)

    lam = np.asarray(prior_precision, dtype=np.float64)
    if lam.ndim == 0:
        Lambda = float(lam) * np.eye(p)
    else:
        lam = lam.reshape(-1)
        if len(lam) != p:
            raise ValueError("prior_precision vector must match J columns.")
        Lambda = np.diag(lam)

    if weights is None:
        w = np.ones(len(y))
    else:
        w = as_np(weights).reshape(-1)
        w = np.maximum(w, 1e-12)
        w = w / max(float(np.mean(w)), 1e-12)

    if not normalize:
        precision = Lambda + np.einsum("ni,nj,n->ij", J, J, w) / float(sigma2_eps)
        cov = np.linalg.inv(precision)
        rhs = np.einsum("ij,j->i", Lambda, m0) + np.einsum(
            "ni,n,n->i", J, y, w
        ) / float(sigma2_eps)
        mean = np.einsum("ij,j->i", cov, rhs)
        return mean, cov

    y_scale = max(float(np.std(y)), 1e-12)
    col_scale = np.maximum(np.max(np.abs(J), axis=0), 1e-12)

    J_s = J / col_scale[None, :]
    y_s = y / y_scale

    # physical theta maps to normalized theta_tilde by
    # J theta = y_scale * J_s theta_tilde
    # theta_tilde = theta * col_scale / y_scale
    m0_s = m0 * col_scale / y_scale

    precision_s = Lambda + np.einsum("ni,nj,n->ij", J_s, J_s, w) / float(sigma2_eps)
    cov_s = np.linalg.inv(precision_s)

    rhs_s = np.einsum("ij,j->i", Lambda, m0_s) + np.einsum(
        "ni,n,n->i", J_s, y_s, w
    ) / float(sigma2_eps)
    mean_s = np.einsum("ij,j->i", cov_s, rhs_s)

    mean = mean_s * y_scale / col_scale
    cov = cov_s * (y_scale**2) / (col_scale[:, None] * col_scale[None, :])

    return mean, cov


# ============================================================
# Primitive polynomial library
# ============================================================


@dataclass
class PolynomialBasis:
    n_features: int
    degree: int = 4
    min_degree: int = 0
    symbols: Sequence[str] = ("x", "y", "z", "u", "v", "w", "a", "b")

    def __post_init__(self):
        chars = list(self.symbols)[: self.n_features]
        exponents = []
        names = []

        for d in range(self.min_degree, self.degree + 1):
            for combo in combinations_with_replacement(range(self.n_features), d):
                exp = np.zeros(self.n_features, dtype=np.int32)
                counts: dict[str, int] = {}

                for idx in combo:
                    exp[idx] += 1
                    counts[chars[idx]] = counts.get(chars[idx], 0) + 1

                exponents.append(exp)

                if d == 0:
                    names.append("1")
                else:
                    pieces = []
                    for key, val in counts.items():
                        pieces.append(f"{key}^{val}" if val > 1 else key)
                    names.append("*".join(pieces))

        self.exponents = np.asarray(exponents, dtype=np.int32)
        self.names = names

    def transform(self, X: ArrayLike) -> np.ndarray:
        X = as_np(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        if X.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {X.shape[1]}.")

        with np.errstate(over="ignore", invalid="ignore"):
            Phi = np.prod(X[:, None, :] ** self.exponents[None, :, :], axis=-1)

        return np.where(np.isfinite(Phi), Phi, 0.0)


# ============================================================
# Terms
# ============================================================


class BaseTerm:
    @property
    def name(self) -> str:
        raise NotImplementedError

    def evaluate(self, Theta: ArrayLike) -> np.ndarray:
        raise NotImplementedError


@dataclass
class PrimitiveTerm(BaseTerm):
    term_name: str
    index: int

    @property
    def name(self) -> str:
        return self.term_name

    def evaluate(self, Theta: ArrayLike) -> np.ndarray:
        Theta = as_np(Theta)
        return Theta[:, self.index]


def activation_jax(Z: jnp.ndarray, act_ids: tuple[int, ...]) -> jnp.ndarray:
    outs = []
    for j, act_id in enumerate(act_ids):
        z = Z[:, j]
        if act_id == 0:
            outs.append(z)
        elif act_id == 1:
            outs.append(z**2)
        elif act_id == 2:
            outs.append(z**3)
        elif act_id == 3:
            outs.append(jnp.sin(z))
        elif act_id == 4:
            outs.append(jnp.cos(z))
        elif act_id == 5:
            outs.append(jnp.tanh(z))
        else:
            outs.append(jnp.exp(jnp.clip(z, -6.0, 6.0)))

    return jnp.stack(outs, axis=1)


def activation_np(Z: np.ndarray, act_ids: tuple[int, ...]) -> np.ndarray:
    return np.asarray(activation_jax(jnp.asarray(Z, dtype=jnp.float64), act_ids))


def fmt_signed(x: float) -> str:
    return f"{x:+.3g}"


@dataclass
class SINDyKANTerm(BaseTerm):
    activation: str
    act_id: int
    c: float
    a: np.ndarray
    bias: float
    theta_mu: np.ndarray
    theta_sd: np.ndarray
    primitive_names: Sequence[str]
    keep_terms: int = 4

    @property
    def name(self) -> str:
        idx = np.argsort(np.abs(self.a))[-self.keep_terms :][::-1]
        pieces = [
            f"{fmt_signed(float(self.a[i]))}*{self.primitive_names[i]}"
            for i in idx
            if abs(float(self.a[i])) > 1e-6
        ]

        inner = " ".join(pieces) if pieces else "0"

        if abs(self.bias) > 1e-6:
            inner = f"{inner} {fmt_signed(float(self.bias))}"

        return f"{self.c:.3g}*{self.activation}({inner})"

    def evaluate(self, Theta: ArrayLike) -> np.ndarray:
        Theta = as_np(Theta)
        Xn = (Theta - self.theta_mu) / self.theta_sd
        z = np.einsum("ni,i->n", Xn, self.a) + self.bias
        return self.c * activation_np(z[:, None], (self.act_id,))[:, 0]


@dataclass
class ProductTerm(BaseTerm):
    left: BaseTerm
    right: BaseTerm

    @property
    def name(self) -> str:
        return f"({self.left.name})*({self.right.name})"

    def evaluate(self, Theta: ArrayLike) -> np.ndarray:
        return self.left.evaluate(Theta) * self.right.evaluate(Theta)


@dataclass
class TermLibrary:
    primitive_terms: list[PrimitiveTerm] = field(default_factory=list)
    kan_terms: list[SINDyKANTerm] = field(default_factory=list)
    product_terms: list[ProductTerm] = field(default_factory=list)

    @property
    def terms(self) -> list[BaseTerm]:
        return [*self.primitive_terms, *self.kan_terms, *self.product_terms]

    @property
    def names(self) -> list[str]:
        return [t.name for t in self.terms]

    def matrix(self, Theta: ArrayLike) -> np.ndarray:
        Theta = as_np(Theta)
        if not self.terms:
            return np.empty((Theta.shape[0], 0), dtype=np.float64)

        return np.column_stack([t.evaluate(Theta) for t in self.terms])


# ============================================================
# Sparse gate selector
# ============================================================


@dataclass
class SparseRefitResult:
    coef: np.ndarray
    mask: np.ndarray
    probs: np.ndarray
    names: list[str]

    @property
    def selected_names(self) -> list[str]:
        return [n for n, m in zip(self.names, self.mask) if bool(m)]


def sparse_gate_refit(
    Phi: ArrayLike,
    y: ArrayLike,
    names: Sequence[str],
    *,
    weights: ArrayLike | None = None,
    steps: int = 1000,
    lr: float = 2e-3,
    k_target: int = 4,
    seed: int = 0,
    threshold: float = 0.05,
    rho_init: float = 1e-2,
    rho_growth: float = 1.5,
    rho_max: float = 10.0,
    binary_penalty: float = 1e-3,
    feature_l2: ArrayLike | None = None,
    strict_topk: bool = False,
    refit_ridge: float | np.ndarray = 1e-6,
    show_progress: bool = False,
    progress_desc: str = "mapper sparse gate",
) -> SparseRefitResult:
    """
    Sparse support selection with straight-through gates.

    Forward gate:

        hard_m = 1[sigmoid(zeta_m) > threshold]

    Straight-through gate:

        z_m = hard_m + pi_m - stop_gradient(pi_m)

    Budget:

        sum_m pi_m <= k_target

    """
    Phi = as_np(Phi)
    y = as_np(y).reshape(-1)
    names = list(names)

    if Phi.shape[1] == 0:
        return SparseRefitResult(
            np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0), names
        )

    n, M = Phi.shape

    col_scale = np.maximum(np.max(np.abs(Phi), axis=0), 1e-12)
    y_mu = float(np.mean(y))
    y_sd = max(float(np.std(y)), 1e-12)

    X = jnp.asarray(Phi / col_scale[None, :], dtype=jnp.float64)
    Y = jnp.asarray((y - y_mu) / y_sd, dtype=jnp.float64)

    if weights is None:
        W = jnp.ones(n, dtype=jnp.float64)
    else:
        w = as_np(weights).reshape(-1)
        w = np.maximum(w, 1e-12)
        w = w / max(float(np.mean(w)), 1e-12)
        W = jnp.asarray(w, dtype=jnp.float64)

    if feature_l2 is None:
        feature_l2_j = jnp.zeros(M, dtype=jnp.float64)
    else:
        feature_l2_j = jnp.asarray(as_np(feature_l2).reshape(-1), dtype=jnp.float64)

    rng = jax.random.PRNGKey(seed)
    k1, k2 = jax.random.split(rng)

    params = {
        "w": 0.01 * jax.random.normal(k1, (M,), dtype=jnp.float64),
        "gate": 0.01 * jax.random.normal(k2, (M,), dtype=jnp.float64) + 0.2,
    }

    opt = optax.adam(optax.cosine_decay_schedule(lr, max(1, steps)))
    opt_state = opt.init(params)

    lam = 0.0
    rho = float(rho_init)
    last_violation = np.inf

    def loss_fn(p, lam_, rho_):
        probs = jax.nn.sigmoid(p["gate"])
        hard = (probs > threshold).astype(jnp.float64)
        z = hard + probs - jax.lax.stop_gradient(probs)

        pred = X @ (z * p["w"])
        resid = pred - Y

        mse = jnp.mean(W * resid**2)

        count_violation = jnp.sum(probs) - float(k_target)
        aug = (
            lam_ * count_violation + 0.5 * rho_ * jnp.maximum(count_violation, 0.0) ** 2
        )

        binary = binary_penalty * jnp.sum(probs * (1.0 - probs))
        l2 = jnp.sum(feature_l2_j * (z * p["w"]) ** 2)

        return mse + aug + binary + l2

    @jax.jit
    def step(p, state, lam_, rho_):
        loss, grads = jax.value_and_grad(loss_fn)(p, lam_, rho_)
        updates, state = opt.update(grads, state, p)
        p = optax.apply_updates(p, updates)
        return p, state, loss

    dual_every = max(10, steps // 20)

    iterator = range(max(1, steps))
    if show_progress and tqdm is not None:
        iterator = tqdm(iterator, desc=progress_desc, leave=False)

    for i in iterator:
        params, opt_state, _ = step(params, opt_state, lam, rho)

        if i > steps // 10 and i % dual_every == 0:
            probs = np.asarray(jax.nn.sigmoid(params["gate"]))
            violation = float(probs.sum() - k_target)

            lam = max(0.0, lam + rho * violation)

            if violation > 0.0 and violation >= 0.98 * last_violation:
                rho = min(rho_growth * rho, rho_max)

            last_violation = violation

    probs = np.asarray(jax.nn.sigmoid(params["gate"]))

    if strict_topk:
        keep = np.argsort(probs)[-min(max(1, k_target), len(probs)) :]
        mask = np.zeros_like(probs, dtype=bool)
        mask[keep] = True
    else:
        mask = probs > threshold
        if not np.any(mask):
            mask[np.argmax(probs)] = True

    coef = np.zeros(M, dtype=np.float64)

    ridge_arr = np.asarray(refit_ridge, dtype=np.float64)
    if ridge_arr.ndim == 0:
        ridge_sel = float(ridge_arr)
    else:
        ridge_sel = ridge_arr.reshape(-1)[mask]

    coef[mask] = ridge_fit(Phi[:, mask], y, ridge=ridge_sel, weights=weights)

    return SparseRefitResult(coef=coef, mask=mask, probs=probs, names=names)


# ============================================================
# SINDy-KAN atom fitting
# ============================================================


@dataclass
class SINDyKANFit:
    terms: list[SINDyKANTerm]
    probs: np.ndarray
    selected_mask: np.ndarray


def fit_sindy_kan_terms(
    Theta: ArrayLike,
    y: ArrayLike,
    primitive_names: Sequence[str],
    *,
    weights: ArrayLike | None = None,
    steps: int = 3000,
    width: int = 24,
    lr: float = 2e-3,
    kan_k_target: int = 4,
    kan_candidates: int = 0,
    threshold: float = 0.05,
    rho_init: float = 1e-2,
    rho_growth: float = 1.5,
    rho_max: float = 10.0,
    binary_penalty: float = 1e-3,
    inner_l1: float = 1e-4,
    seed: int = 0,
    strict_topk: bool = False,
    show_progress: bool = False,
    progress_desc: str = "mapper KAN atoms",
) -> SINDyKANFit:
    """
    Learns atoms of the form

        psi_j(Theta)
        =
        c_j act_j(a_j^T normalized(Theta) + b_j).

    These are not the final law. They are candidate library terms.
    """
    Theta = as_np(Theta)
    y = as_np(y).reshape(-1)

    n, M = Theta.shape
    width = int(width)

    theta_mu = Theta.mean(axis=0)
    theta_sd = np.maximum(Theta.std(axis=0), 1e-8)

    y_mu = float(y.mean())
    y_sd = max(float(y.std()), 1e-8)

    X = jnp.asarray((Theta - theta_mu) / theta_sd, dtype=jnp.float64)
    Y = jnp.asarray((y - y_mu) / y_sd, dtype=jnp.float64)

    if weights is None:
        W = jnp.ones(n, dtype=jnp.float64)
    else:
        w = as_np(weights).reshape(-1)
        w = np.maximum(w, 1e-12)
        w = w / max(float(np.mean(w)), 1e-12)
        W = jnp.asarray(w, dtype=jnp.float64)

    act_ids = tuple(j % len(ACTIVATIONS) for j in range(width))

    rng = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(rng, 4)

    params = {
        "A": 0.05 * jax.random.normal(k1, (M, width), dtype=jnp.float64),
        "b": 0.01 * jax.random.normal(k2, (width,), dtype=jnp.float64),
        "c": 0.05 * jax.random.normal(k3, (width,), dtype=jnp.float64),
        "gate": 0.01 * jax.random.normal(k4, (width,), dtype=jnp.float64) + 0.2,
    }

    opt = optax.adam(optax.cosine_decay_schedule(lr, max(1, steps)))
    opt_state = opt.init(params)

    lam = 0.0
    rho = float(rho_init)
    last_violation = np.inf

    def loss_fn(p, lam_, rho_):
        H = activation_jax(X @ p["A"] + p["b"][None, :], act_ids)

        probs = jax.nn.sigmoid(p["gate"])
        hard = (probs > threshold).astype(jnp.float64)
        z = hard + probs - jax.lax.stop_gradient(probs)

        pred = H @ (z * p["c"])
        resid = pred - Y

        mse = jnp.mean(W * resid**2)

        count_violation = jnp.sum(probs) - float(kan_k_target)
        aug = (
            lam_ * count_violation + 0.5 * rho_ * jnp.maximum(count_violation, 0.0) ** 2
        )

        binary = binary_penalty * jnp.sum(probs * (1.0 - probs))
        inner = inner_l1 * jnp.mean(jnp.abs(p["A"]))

        return mse + aug + binary + inner

    @jax.jit
    def step(p, state, lam_, rho_):
        loss, grads = jax.value_and_grad(loss_fn)(p, lam_, rho_)
        updates, state = opt.update(grads, state, p)
        p = optax.apply_updates(p, updates)
        return p, state, loss

    dual_every = max(10, steps // 20)

    iterator = range(max(1, steps))
    if show_progress and tqdm is not None:
        iterator = tqdm(iterator, desc=progress_desc, leave=False)

    for i in iterator:
        params, opt_state, _ = step(params, opt_state, lam, rho)

        if i > steps // 10 and i % dual_every == 0:
            probs = np.asarray(jax.nn.sigmoid(params["gate"]))
            violation = float(probs.sum() - kan_k_target)

            lam = max(0.0, lam + rho * violation)

            if violation > 0.0 and violation >= 0.98 * last_violation:
                rho = min(rho_growth * rho, rho_max)

            last_violation = violation

    probs = np.asarray(jax.nn.sigmoid(params["gate"]))

    if kan_candidates > 0:
        keep = np.argsort(probs)[-min(kan_candidates, len(probs)) :]
        selected = np.zeros_like(probs, dtype=bool)
        selected[keep] = True
    elif strict_topk:
        keep = np.argsort(probs)[-min(max(1, kan_k_target), len(probs)) :]
        selected = np.zeros_like(probs, dtype=bool)
        selected[keep] = True
    else:
        selected = probs > threshold
        if not np.any(selected):
            selected[np.argmax(probs)] = True

    A = np.asarray(params["A"])
    b = np.asarray(params["b"])
    c = np.asarray(params["c"]) * y_sd

    terms = []
    for j in np.flatnonzero(selected):
        terms.append(
            SINDyKANTerm(
                activation=ACTIVATIONS[act_ids[j]],
                act_id=act_ids[j],
                c=float(c[j]),
                a=A[:, j],
                bias=float(b[j]),
                theta_mu=theta_mu,
                theta_sd=theta_sd,
                primitive_names=list(primitive_names),
            )
        )

    return SINDyKANFit(terms=terms, probs=probs, selected_mask=selected)


# ============================================================
# Product terms
# ============================================================


def build_product_terms(
    kan_terms: list[SINDyKANTerm],
    Theta_fit: ArrayLike,
    y_fit: ArrayLike,
    *,
    base_fit: ArrayLike,
    max_products: int = 20,
    val_frac: float = 0.25,
    seed: int = 0,
    product_ridge: float = 1e-4,
) -> list[ProductTerm]:
    """
    Screen pairwise KAN products by validation residual improvement.
    """
    if max_products <= 0 or len(kan_terms) < 2:
        return []

    Theta_fit = as_np(Theta_fit)
    base_fit = as_np(base_fit)
    y_fit = as_np(y_fit).reshape(-1)

    pairs = [
        (i, j) for i in range(len(kan_terms)) for j in range(i + 1, len(kan_terms))
    ]
    raw = []

    for i, j in pairs:
        raw.append(kan_terms[i].evaluate(Theta_fit) * kan_terms[j].evaluate(Theta_fit))

    raw = np.column_stack(raw)

    fit_idx, val_idx = train_val_split(
        len(y_fit),
        seed=seed,
        val_frac=val_frac,
        strategy="random",
    )

    base_coef = ridge_fit(base_fit[fit_idx], y_fit[fit_idx], ridge=1e-6)
    fit_resid = y_fit[fit_idx] - ridge_predict(base_fit[fit_idx], base_coef)
    val_resid = y_fit[val_idx] - ridge_predict(base_fit[val_idx], base_coef)

    base_val_mse = float(np.mean(val_resid**2))

    scores = []
    for k in range(raw.shape[1]):
        col_fit = raw[fit_idx, k : k + 1]
        col_val = raw[val_idx, k : k + 1]

        if np.std(col_fit[:, 0]) < 1e-12:
            scores.append(-np.inf)
            continue

        coef = ridge_fit(col_fit, fit_resid, ridge=product_ridge)
        val_mse = float(np.mean((val_resid - ridge_predict(col_val, coef)) ** 2))
        scores.append(base_val_mse - val_mse)

    scores = np.asarray(scores)

    keep = np.flatnonzero(scores > 0.0)
    if keep.size == 0:
        return []

    keep = keep[np.argsort(scores[keep])[-min(max_products, len(keep)) :][::-1]]

    return [
        ProductTerm(kan_terms[i], kan_terms[j])
        for i, j in (pairs[int(k)] for k in keep)
    ]


# ============================================================
# Main mapper
# ============================================================


@dataclass
class MapperConfig:
    degree: int = 4
    min_degree: int = 0

    primitive_ks: tuple[int, ...] = (1, 2, 4, 8, 16)
    final_k_target: int = 8

    selector_good_nrmse: float = 0.05
    selector_product_try_ratio: float = 1.10
    selector_val_frac: float = 0.25
    selector_split: Literal["tail", "random"] = "tail"

    steps: int = 1000
    primitive_lr: float = 3e-3
    lr: float = 2e-3

    width: int = 24
    kan_k_target: int = 8
    kan_candidates: int = 10
    kan_product_terms: int = 20

    train_threshold: float = 0.05
    rho_init: float = 1e-2
    rho_growth: float = 1.5
    rho_max: float = 10.0
    binary_penalty: float = 1e-3
    inner_l1: float = 1e-4
    strict_topk: bool = False

    product_ridge: float = 1e-2
    product_l2: float = 1e-3

    use_products: bool = True
    use_bayesian_refit: bool = True
    sigma2_eps: float = 1.0

    optuna_trials: int = 0
    optuna_timeout: int | None = None

    seed: int = 0
    show_progress: bool = False


@dataclass
class MapperPrediction:
    mean: np.ndarray
    epistemic_var: np.ndarray
    aleatoric_var: np.ndarray
    total_var: np.ndarray

    @property
    def epistemic_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.epistemic_var, 0.0))

    @property
    def aleatoric_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.aleatoric_var, 0.0))

    @property
    def total_std(self) -> np.ndarray:
        return np.sqrt(np.maximum(self.total_var, 0.0))


@dataclass
class MapperFitResult:
    method: str
    coef_mean: np.ndarray
    coef_cov: np.ndarray | None

    basis: PolynomialBasis
    library: TermLibrary

    selected_indices: np.ndarray
    selected_terms: list[str]

    known_dim: int
    residual_sigma2: float

    train_nrmse: float
    selector_val_nrmse: float

    metadata: dict = field(default_factory=dict)

    @property
    def mu(self) -> np.ndarray:
        return self.coef_mean[: self.known_dim]

    @property
    def w(self) -> np.ndarray:
        return self.coef_mean[self.known_dim :]

    def law_string(self, max_terms: int = 20) -> str:
        pieces = []

        for j, c in enumerate(self.mu):
            pieces.append(f"{float(c):+.6g}*Phi[{j}]")

        for name, c in zip(self.selected_terms, self.w):
            pieces.append(f"{float(c):+.6g}*{name}")

        if not pieces:
            return "0"

        out = pieces[:max_terms]
        if len(pieces) > max_terms:
            out.append(f"...(+{len(pieces) - max_terms})")

        return " ".join(out)


class Mapper:
    """
    CoDyna final symbolic mapper.

    Learns:

        eta_total(chi)
        =
        mu^T Phi(chi)
        +
        sum_{m in S} w_m psi_m(chi)

    Inputs from identification:

        X_train        = chi_hat
        y_train        = eta_hat
        Phi_train      = known physical features, optional
        eta_var_train  = Sigma_eta,k, optional
        weights_train  = 1 / (eta_var_train + eps), optional

    Uncertainty:

        total variance
        =
        epistemic mapper variance
        +
        aleatoric identification variance.

    """

    def __init__(
        self,
        *,
        X_train: ArrayLike,
        y_train: ArrayLike,
        Phi_train: ArrayLike | None = None,
        eta_var_train: ArrayLike | None = None,
        weights_train: ArrayLike | None = None,
        known_names: Sequence[str] | None = None,
        config: MapperConfig | None = None,
    ):
        self.config = config or MapperConfig()

        X_train = as_np(X_train)
        if X_train.ndim == 1:
            X_train = X_train.reshape(-1, 1)

        y_train = as_np(y_train).reshape(-1)

        if X_train.shape[0] != y_train.shape[0]:
            raise ValueError("X_train and y_train have incompatible first dimensions.")

        if Phi_train is not None:
            Phi_train = as_np(Phi_train)
            if Phi_train.ndim == 1:
                Phi_train = Phi_train.reshape(-1, 1)
            if Phi_train.shape[0] != X_train.shape[0]:
                raise ValueError(
                    "Phi_train and X_train have incompatible first dimensions."
                )

        if eta_var_train is not None and weights_train is not None:
            raise ValueError("Pass either eta_var_train or weights_train, not both.")

        if eta_var_train is not None:
            eta_var_train = as_np(eta_var_train).reshape(-1)
            weights_train = 1.0 / np.maximum(eta_var_train, 1e-12)

        if weights_train is not None:
            weights_train = as_np(weights_train).reshape(-1)
            if weights_train.shape[0] != X_train.shape[0]:
                raise ValueError("weights_train must have shape (n_samples,).")

        self.X_train = X_train
        self.y_train = y_train
        self.Phi_train = Phi_train
        self.weights_train = weights_train
        self.eta_var_train = eta_var_train

        self.known_names = list(known_names) if known_names is not None else []
        self.result: MapperFitResult | None = None

    def _make_basis_and_theta(
        self, X: np.ndarray
    ) -> tuple[PolynomialBasis, np.ndarray]:
        basis = PolynomialBasis(
            n_features=X.shape[1],
            degree=self.config.degree,
            min_degree=self.config.min_degree,
        )
        Theta = basis.transform(X)
        return basis, Theta

    def _known_residual(
        self,
        Phi: np.ndarray | None,
        y: np.ndarray,
        weights: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if Phi is None or Phi.shape[1] == 0:
            return np.zeros(0), y.copy()

        mu0 = ridge_fit(Phi, y, ridge=1e-8, weights=weights)
        residual = y - ridge_predict(Phi, mu0)
        return mu0, residual

    def _joint_design(
        self,
        Phi: np.ndarray | None,
        C: np.ndarray | None,
    ) -> np.ndarray:
        blocks = []

        if Phi is not None and Phi.shape[1] > 0:
            blocks.append(Phi)

        if C is not None and C.shape[1] > 0:
            blocks.append(C)

        if not blocks:
            n = 0
            if Phi is not None:
                n = Phi.shape[0]
            elif C is not None:
                n = C.shape[0]
            return np.empty((n, 0))

        return np.column_stack(blocks)

    def _final_refit(
        self,
        *,
        Phi_fit: np.ndarray | None,
        C_fit: np.ndarray,
        y_fit: np.ndarray,
        weights_fit: np.ndarray | None,
        product_count: int,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
        J = self._joint_design(Phi_fit, C_fit)

        known_dim = 0 if Phi_fit is None else Phi_fit.shape[1]
        closure_dim = C_fit.shape[1]
        regular_count = closure_dim - product_count

        prior_precision = np.asarray(
            [1e-8] * known_dim
            + [1e-6] * regular_count
            + [self.config.product_ridge] * product_count,
            dtype=np.float64,
        )

        if self.config.use_bayesian_refit:
            coef, cov = bayesian_linear_refit(
                J,
                y_fit,
                weights=weights_fit,
                prior_precision=prior_precision,
                sigma2_eps=self.config.sigma2_eps,
                normalize=True,
            )
        else:
            coef = ridge_fit(J, y_fit, ridge=prior_precision, weights=weights_fit)
            cov = None

        pred = ridge_predict(J, coef)

        resid = pred.reshape(-1) - y_fit.reshape(-1)
        dof = max(1, len(y_fit) - len(coef))

        if weights_fit is not None:
            w = np.maximum(weights_fit.reshape(-1), 1e-12)
            w = w / max(float(np.mean(w)), 1e-12)
            residual_sigma2 = float(np.sum(w * resid**2) / dof)
        else:
            residual_sigma2 = float(np.sum(resid**2) / dof)

        return coef, cov, pred, residual_sigma2

    def _fit_candidate(
        self,
        *,
        kind: Literal["primitive", "kan", "kan_products"],
        X_fit: np.ndarray,
        y_fit: np.ndarray,
        Phi_fit: np.ndarray | None,
        weights_fit: np.ndarray | None,
        X_val: np.ndarray,
        y_val: np.ndarray,
        Phi_val: np.ndarray | None,
        weights_val: np.ndarray | None,
        k_target: int,
        seed_offset: int,
    ) -> dict:
        cfg = self.config

        basis, Theta_fit = self._make_basis_and_theta(X_fit)
        Theta_val = basis.transform(X_val)

        primitive_terms = [PrimitiveTerm(name, i) for i, name in enumerate(basis.names)]

        _, residual_fit = self._known_residual(Phi_fit, y_fit, weights_fit)

        if kind == "primitive":
            lib = TermLibrary(primitive_terms=primitive_terms)
            Full_fit = Theta_fit
            Full_val = Theta_val
            names = basis.names
            product_count = 0

        else:
            kan_fit = fit_sindy_kan_terms(
                Theta_fit,
                residual_fit,
                basis.names,
                weights=weights_fit,
                steps=cfg.steps,
                width=cfg.width,
                lr=cfg.lr,
                kan_k_target=cfg.kan_k_target,
                kan_candidates=cfg.kan_candidates,
                threshold=cfg.train_threshold,
                rho_init=cfg.rho_init,
                rho_growth=cfg.rho_growth,
                rho_max=cfg.rho_max,
                binary_penalty=cfg.binary_penalty,
                inner_l1=cfg.inner_l1,
                seed=cfg.seed + seed_offset,
                strict_topk=cfg.strict_topk,
                show_progress=cfg.show_progress,
                progress_desc=f"mapper {kind} atoms",
            )

            lib = TermLibrary(
                primitive_terms=primitive_terms,
                kan_terms=kan_fit.terms,
                product_terms=[],
            )

            base_fit = lib.matrix(Theta_fit)

            if kind == "kan_products" and cfg.use_products:
                products = build_product_terms(
                    kan_fit.terms,
                    Theta_fit,
                    residual_fit,
                    base_fit=base_fit,
                    max_products=cfg.kan_product_terms,
                    val_frac=0.25,
                    seed=cfg.seed + 101 + seed_offset,
                    product_ridge=cfg.product_ridge,
                )
                lib.product_terms = products

            Full_fit = lib.matrix(Theta_fit)
            Full_val = lib.matrix(Theta_val)
            names = lib.names
            product_count = len(lib.product_terms)

        feature_l2 = np.zeros(len(names), dtype=np.float64)
        refit_ridge = np.full(len(names), 1e-6, dtype=np.float64)

        if product_count > 0:
            feature_l2[-product_count:] = cfg.product_l2
            refit_ridge[-product_count:] = cfg.product_ridge

        sparse = sparse_gate_refit(
            Full_fit,
            residual_fit,
            names,
            weights=weights_fit,
            steps=max(100, cfg.steps // 2),
            lr=cfg.primitive_lr if kind == "primitive" else cfg.lr,
            k_target=k_target,
            seed=cfg.seed + 17 + seed_offset,
            threshold=cfg.train_threshold,
            rho_init=cfg.rho_init,
            rho_growth=cfg.rho_growth,
            rho_max=cfg.rho_max,
            binary_penalty=cfg.binary_penalty,
            feature_l2=feature_l2,
            strict_topk=cfg.strict_topk,
            refit_ridge=refit_ridge,
            show_progress=cfg.show_progress,
            progress_desc=f"mapper {kind} sparse gate",
        )

        selected_idx = np.flatnonzero(sparse.mask)
        selected_terms = [names[i] for i in selected_idx]

        C_fit = Full_fit[:, selected_idx]
        C_val = Full_val[:, selected_idx]

        selected_product_count = (
            int(np.sum(selected_idx >= len(names) - product_count))
            if product_count
            else 0
        )

        coef, cov, pred_fit, residual_sigma2 = self._final_refit(
            Phi_fit=Phi_fit,
            C_fit=C_fit,
            y_fit=y_fit,
            weights_fit=weights_fit,
            product_count=selected_product_count,
        )

        J_val = self._joint_design(Phi_val, C_val)
        pred_val = ridge_predict(J_val, coef)

        return {
            "kind": kind,
            "basis": basis,
            "library": lib,
            "selected_idx": selected_idx,
            "selected_terms": selected_terms,
            "coef": coef,
            "cov": cov,
            "pred_fit": pred_fit,
            "pred_val": pred_val,
            "train_nrmse": nrmse(pred_fit, y_fit),
            "val_nrmse": nrmse(pred_val, y_val),
            "residual_sigma2": residual_sigma2,
            "k_target": k_target,
            "product_count": selected_product_count,
        }

    def _fit_once(self, cfg: MapperConfig) -> MapperFitResult:
        old_cfg = self.config
        self.config = cfg

        try:
            X = self.X_train
            y = self.y_train
            Phi = self.Phi_train
            weights = self.weights_train

            fit_idx, val_idx = train_val_split(
                len(y),
                seed=cfg.seed + 911,
                val_frac=cfg.selector_val_frac,
                strategy=cfg.selector_split,
            )

            X_fit, X_val = X[fit_idx], X[val_idx]
            y_fit, y_val = y[fit_idx], y[val_idx]

            Phi_fit = None if Phi is None else Phi[fit_idx]
            Phi_val = None if Phi is None else Phi[val_idx]

            w_fit = None if weights is None else weights[fit_idx]
            w_val = None if weights is None else weights[val_idx]

            candidates = []

            for n, k in enumerate(cfg.primitive_ks):
                candidates.append(
                    self._fit_candidate(
                        kind="primitive",
                        X_fit=X_fit,
                        y_fit=y_fit,
                        Phi_fit=Phi_fit,
                        weights_fit=w_fit,
                        X_val=X_val,
                        y_val=y_val,
                        Phi_val=Phi_val,
                        weights_val=w_val,
                        k_target=int(k),
                        seed_offset=100 * n,
                    )
                )

            best = min(candidates, key=lambda c: (c["val_nrmse"], c["k_target"]))

            if best["val_nrmse"] > cfg.selector_good_nrmse:
                kan = self._fit_candidate(
                    kind="kan",
                    X_fit=X_fit,
                    y_fit=y_fit,
                    Phi_fit=Phi_fit,
                    weights_fit=w_fit,
                    X_val=X_val,
                    y_val=y_val,
                    Phi_val=Phi_val,
                    weights_val=w_val,
                    k_target=cfg.final_k_target,
                    seed_offset=701,
                )
                candidates.append(kan)

                if kan["val_nrmse"] < best["val_nrmse"]:
                    best = kan

                if (
                    cfg.use_products
                    and kan["val_nrmse"]
                    <= best["val_nrmse"] * cfg.selector_product_try_ratio
                ):
                    prod = self._fit_candidate(
                        kind="kan_products",
                        X_fit=X_fit,
                        y_fit=y_fit,
                        Phi_fit=Phi_fit,
                        weights_fit=w_fit,
                        X_val=X_val,
                        y_val=y_val,
                        Phi_val=Phi_val,
                        weights_val=w_val,
                        k_target=cfg.final_k_target,
                        seed_offset=907,
                    )
                    candidates.append(prod)

                    if prod["val_nrmse"] < best["val_nrmse"]:
                        best = prod

            # Retrain selected model family on all training data.
            final = self._fit_candidate(
                kind=best["kind"],
                X_fit=X,
                y_fit=y,
                Phi_fit=Phi,
                weights_fit=weights,
                X_val=X,
                y_val=y,
                Phi_val=Phi,
                weights_val=weights,
                k_target=int(best["k_target"]),
                seed_offset=1301,
            )

            result = MapperFitResult(
                method="auto_selected_" + final["kind"],
                coef_mean=final["coef"],
                coef_cov=final["cov"],
                basis=final["basis"],
                library=final["library"],
                selected_indices=final["selected_idx"],
                selected_terms=final["selected_terms"],
                known_dim=0 if Phi is None else Phi.shape[1],
                residual_sigma2=final["residual_sigma2"],
                train_nrmse=final["train_nrmse"],
                selector_val_nrmse=best["val_nrmse"],
                metadata={
                    "selector_best_kind": best["kind"],
                    "selector_best_k": best["k_target"],
                    "selector_best_val_nrmse": best["val_nrmse"],
                    "candidates": [
                        {
                            "kind": c["kind"],
                            "k_target": c["k_target"],
                            "train_nrmse": c["train_nrmse"],
                            "val_nrmse": c["val_nrmse"],
                            "active_count": len(c["selected_terms"]),
                        }
                        for c in candidates
                    ],
                },
            )

            self.result = result
            return result

        finally:
            self.config = old_cfg

    def fit(self) -> MapperFitResult:
        if self.config.optuna_trials and self.config.optuna_trials > 0:
            return self.fit_with_optuna(
                n_trials=self.config.optuna_trials,
                timeout=self.config.optuna_timeout,
            )

        return self._fit_once(self.config)

    def fit_with_optuna(
        self,
        *,
        n_trials: int = 8,
        timeout: int | None = None,
    ) -> MapperFitResult:
        if optuna is None:
            warnings.warn("optuna is not installed. Falling back to normal fit.")
            cfg = MapperConfig(**{**self.config.__dict__, "optuna_trials": 0})
            return self._fit_once(cfg)

        base = self.config

        def objective(trial):
            final_k = trial.suggest_categorical("final_k_target", [1, 2, 4, 8, 16])
            max_primitive_k = trial.suggest_categorical(
                "max_primitive_k", [1, 2, 4, 8, 16]
            )
            threshold = trial.suggest_float("train_threshold", 0.02, 0.10)
            width = trial.suggest_categorical("width", [16, 24, 32])
            kan_product_terms = trial.suggest_categorical(
                "kan_product_terms", [0, 10, 20, 40]
            )

            primitive_ks = tuple(
                k for k in (1, 2, 4, 8, 16) if k <= int(max_primitive_k)
            )

            cfg = MapperConfig(
                **{
                    **base.__dict__,
                    "primitive_ks": primitive_ks,
                    "final_k_target": int(final_k),
                    "train_threshold": float(threshold),
                    "width": int(width),
                    "kan_product_terms": int(kan_product_terms),
                    "optuna_trials": 0,
                }
            )

            res = self._fit_once(cfg)

            score = float(res.selector_val_nrmse)
            score += 1e-4 * len(res.selected_terms)

            return score

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=base.seed),
        )

        study.optimize(
            objective,
            n_trials=int(n_trials),
            timeout=timeout,
            show_progress_bar=False,
        )

        best = study.best_params

        primitive_ks = tuple(
            k for k in (1, 2, 4, 8, 16) if k <= int(best["max_primitive_k"])
        )

        best_cfg = MapperConfig(
            **{
                **base.__dict__,
                "primitive_ks": primitive_ks,
                "final_k_target": int(best["final_k_target"]),
                "train_threshold": float(best["train_threshold"]),
                "width": int(best["width"]),
                "kan_product_terms": int(best["kan_product_terms"]),
                "optuna_trials": 0,
            }
        )

        res = self._fit_once(best_cfg)

        res.metadata.update(
            {
                "optuna_enabled": True,
                "optuna_trials": int(n_trials),
                "optuna_best_value": float(study.best_value),
                "optuna_best_params": dict(best),
            }
        )

        return res

    def _selected_closure_matrix(self, X: ArrayLike) -> np.ndarray:
        if self.result is None:
            raise RuntimeError("Call fit() first.")

        X = as_np(X)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        Theta = self.result.basis.transform(X)
        Full = self.result.library.matrix(Theta)

        return Full[:, self.result.selected_indices]

    def predict(
        self,
        X: ArrayLike,
        Phi_known: ArrayLike | None = None,
        *,
        eta_aleatoric_var: ArrayLike | None = None,
        eta_precision: ArrayLike | None = None,
        include_homoscedastic_mapper_noise: bool = False,
        return_components: bool = False,
    ) -> np.ndarray | MapperPrediction:
        """
        Predict eta_total and uncertainty.

        Total law of variance:

            Var(eta_*)
            =
            E_theta[Var(eta_* | theta)]
            +
            Var_theta(E[eta_* | theta])

        In this implementation:

            epistemic_var
            =
            f_*^T Sigma_theta f_*

            aleatoric_var
            =
            eta_aleatoric_var

        or, if precision is provided,

            aleatoric_var
            =
            residual_sigma2 / eta_precision.

        Notes
        -----
        In prognosis, if the learned symbolic law is treated as deterministic
        conditional on theta, you may not have eta_aleatoric_var at future
        points. Then the uncertainty injected as R_eta should usually be
        epistemic_var only.

        In mapping evaluation against inferred eta_hat, pass eta_aleatoric_var
        or eta_precision to obtain total uncertainty against the noisy inferred
        latent target.
        """
        if self.result is None:
            raise RuntimeError("Call fit() before predict().")

        C = self._selected_closure_matrix(X)

        if Phi_known is not None:
            Phi_known = as_np(Phi_known)
            if Phi_known.ndim == 1:
                Phi_known = Phi_known.reshape(-1, 1)

        if self.result.known_dim > 0 and Phi_known is None:
            raise ValueError("This mapper was fit with known Phi; pass Phi_known.")

        J = self._joint_design(Phi_known, C)

        mean = ridge_predict(J, self.result.coef_mean)

        if self.result.coef_cov is None:
            epistemic_var = np.zeros_like(mean)
        else:
            epistemic_var = np.einsum(
                "ni,ij,nj->n",
                J,
                self.result.coef_cov,
                J,
            )
            epistemic_var = np.maximum(epistemic_var, 0.0)

        if eta_aleatoric_var is not None and eta_precision is not None:
            raise ValueError(
                "Pass either eta_aleatoric_var or eta_precision, not both."
            )

        if eta_aleatoric_var is not None:
            aleatoric_var = as_np(eta_aleatoric_var).reshape(-1)
            aleatoric_var = np.broadcast_to(aleatoric_var, mean.shape).astype(
                np.float64
            )

        elif eta_precision is not None:
            precision = as_np(eta_precision).reshape(-1)
            precision = np.maximum(precision, 1e-12)
            aleatoric_var = self.result.residual_sigma2 / precision
            aleatoric_var = np.broadcast_to(aleatoric_var, mean.shape).astype(
                np.float64
            )

        elif include_homoscedastic_mapper_noise:
            aleatoric_var = np.full_like(mean, self.result.residual_sigma2)

        else:
            aleatoric_var = np.zeros_like(mean)

        aleatoric_var = np.maximum(aleatoric_var, 0.0)
        total_var = epistemic_var + aleatoric_var

        if return_components:
            return MapperPrediction(
                mean=mean,
                epistemic_var=epistemic_var,
                aleatoric_var=aleatoric_var,
                total_var=total_var,
            )

        return mean

    def score(
        self,
        X: ArrayLike,
        y: ArrayLike,
        Phi_known: ArrayLike | None = None,
    ) -> float:
        pred = self.predict(X, Phi_known)
        return nrmse(pred, y)

    def selected_law(self, max_terms: int = 20) -> str:
        if self.result is None:
            raise RuntimeError("Call fit() first.")
        return self.result.law_string(max_terms=max_terms)


# ============================================================
# Minimal example
# ============================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)

    n_train = 600
    n_test = 1000

    Xtr = rng.uniform(-1.5, 1.5, size=(n_train, 1))
    Xte = rng.uniform(-2.0, 2.0, size=(n_test, 1))

    u = Xtr[:, 0]
    u_te = Xte[:, 0]

    u_xx_tr = rng.normal(size=n_train)
    u_xx_te = rng.normal(size=n_test)

    Phi_tr = (-u_xx_tr)[:, None]
    Phi_te = (-u_xx_te)[:, None]

    mu_true = np.array([1e-4])

    eta_clean_tr = Phi_tr @ mu_true + 5.0 * u**3
    eta_clean_te = Phi_te @ mu_true + 5.0 * u_te**3

    # Identification uncertainty: heteroscedastic aleatoric variance.
    eta_var_tr = 0.01 + 0.02 * np.abs(Xtr[:, 0])
    noise = np.sqrt(eta_var_tr) * rng.normal(size=n_train)

    eta_hat_tr = eta_clean_tr + noise

    cfg = MapperConfig(
        degree=4,
        min_degree=0,
        steps=800,
        final_k_target=4,
        optuna_trials=0,
        seed=0,
        use_bayesian_refit=True,
    )

    mapper = Mapper(
        X_train=Xtr,
        y_train=eta_hat_tr,
        Phi_train=Phi_tr,
        eta_var_train=eta_var_tr,
        known_names=["sin(x)"],
        config=cfg,
    )

    res = mapper.fit()

    print("method:", res.method)
    print("train NRMSE:", res.train_nrmse)
    print("test NRMSE:", mapper.score(Xte, eta_clean_te, Phi_te))
    print("learned mu:", res.mu, "true mu:", mu_true)
    print("law:", mapper.selected_law())

    # Prognosis-style prediction:
    # Usually inject epistemic mapper uncertainty into R_eta.
    pred_prog = mapper.predict(
        Xte,
        Phi_known=Phi_te,
        return_components=True,
    )

    print("mean shape:", pred_prog.mean.shape)
    print("epistemic std mean:", pred_prog.epistemic_std.mean())

    # Mapping-evaluation-style prediction:
    # If you also have identification uncertainty at new/eval points, include it.
    eta_var_te = 0.01 + 0.02 * np.abs(Xte[:, 0])

    pred_total = mapper.predict(
        Xte,
        Phi_known=Phi_te,
        eta_aleatoric_var=eta_var_te,
        return_components=True,
    )

    print("total std mean:", pred_total.total_std.mean())
