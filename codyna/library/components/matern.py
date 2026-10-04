import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.tree_util


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class MaternComponent:
    regularity: int
    init_chol: bool = True

    lambda_min: float = 1e-12
    lambda_max: float = 1e12
    sigma_min: float = 1e-12
    sigma_max: float = 1e12
    log_min: float = -1e5
    log_max: float = 1e5

    a64: jnp.ndarray = None
    log_coef64: jnp.ndarray = None

    def __post_init__(self):
        if not isinstance(self.regularity, int) or self.regularity < 0:
            raise ValueError("regularity must be a non-negative integer.")

        if (self.a64 is not None) and (self.log_coef64 is not None):
            return

        D = self.regularity + 1

        # a_i = C(D,i), i=0..D-1: coefficients for the last row of companion F
        a_list = [math.comb(D, i) for i in range(0, D)]
        a64 = jnp.array(a_list, dtype=jnp.float64)

        num = math.factorial(D - 1) ** 2
        den = math.factorial(2 * D - 2)
        log_coef64 = jnp.array(math.log(num) - math.log(den), dtype=jnp.float64)

        object.__setattr__(self, "a64", a64)
        object.__setattr__(self, "log_coef64", log_coef64)

    def tree_flatten(self):
        children = ()  # Nothing should be treated as trainable params
        aux = (  # Component shape and properties are fixed at instantiation
            self.regularity,
            self.init_chol,
            self.lambda_min,
            self.lambda_max,
            self.sigma_min,
            self.sigma_max,
            self.log_min,
            self.log_max,
            self.a64,
            self.log_coef64,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (
            regularity,
            init_chol,
            lambda_min,
            lambda_max,
            sigma_min,
            sigma_max,
            log_min,
            log_max,
            a64,
            log_coef64,
        ) = aux
        return cls(
            regularity=regularity,
            init_chol=init_chol,
            lambda_min=lambda_min,
            lambda_max=lambda_max,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            log_min=log_min,
            log_max=log_max,
            a64=a64,
            log_coef64=log_coef64,
        )

    @property
    def D(self):
        return self.regularity + 1

    def _clamp_pos(self, x, xmin, xmax):
        return jnp.clip(x, xmin, xmax)

    def q_scalar(self, lmbda, sigma):
        """
        q = σ^2 * ((D-1)!^2/(2D-2)!) * (2λ)^(2D-1), computed stably
        in log space.
        """
        lmbda = jnp.reshape(jnp.asarray(lmbda), ())
        sigma = jnp.reshape(jnp.asarray(sigma), ())
        dtype = lmbda.dtype

        lmbda = self._clamp_pos(lmbda.astype(dtype), self.lambda_min, self.lambda_max)
        sigma = self._clamp_pos(sigma.astype(dtype), self.sigma_min, self.sigma_max)

        log_coef = self.log_coef64.astype(dtype)
        log2 = jnp.asarray(math.log(2.0), dtype=dtype)

        log_q = (
            2.0 * jnp.log(sigma) + log_coef + (2 * self.D - 1) * (jnp.log(lmbda) + log2)
        )
        log_q = jnp.clip(log_q, self.log_min, self.log_max)
        return jnp.exp(log_q)  # scalar ()

    def matrices(self, lmbda, sigma):
        """
        Build (F, L, Q) for given λ, σ.
        """
        lmbda = jnp.reshape(jnp.asarray(lmbda), ())
        sigma = jnp.reshape(jnp.asarray(sigma), ())
        dtype = lmbda.dtype
        D = self.D

        lmbda = self._clamp_pos(lmbda.astype(dtype), self.lambda_min, self.lambda_max)
        sigma = self._clamp_pos(sigma.astype(dtype), self.sigma_min, self.sigma_max)

        a = self.a64.astype(dtype)

        # Companion drift matrix F
        F = jnp.zeros((D, D), dtype=dtype)
        if D > 1:
            F = F.at[:-1, 1:].set(jnp.eye(D - 1, dtype=dtype))

        # last row: [-a1 λ^D, -a2 λ^(D-1), ..., -aD λ]
        p = jnp.arange(D, 0, -1).astype(dtype)
        expo = jnp.clip(p * jnp.log(lmbda), self.log_min, self.log_max)
        lam_p = jnp.exp(expo)
        F = F.at[-1, :].set(-(a * lam_p))

        # L and Q
        if self.init_chol:
            q = self.q_scalar(lmbda, sigma)
            q = jnp.maximum(q, jnp.finfo(dtype).tiny)
            L = jnp.zeros((D, 1), dtype=dtype).at[-1, 0].set(jnp.sqrt(q))
            Q = jnp.eye(1, dtype=dtype)
        else:
            L = (
                jnp.zeros((D, 1), dtype=dtype)
                .at[-1, 0]
                .set(jnp.asarray(1.0, dtype=dtype))
            )
            Q = self.q_scalar(lmbda, sigma)

        return F, L, Q
