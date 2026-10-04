from dataclasses import dataclass

import jax
import jax.numpy as jnp
import jax.tree_util


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class IWPComponent:
    regularity: int
    init_chol: bool = True

    sigma_min: float = 1e-12
    sigma_max: float = 1e12

    def __post_init__(self):
        if not isinstance(self.regularity, int) or self.regularity < 0:
            raise ValueError("regularity must be a non-negative integer.")

    def tree_flatten(self):
        children = ()
        aux = (
            self.regularity,
            self.init_chol,
            self.sigma_min,
            self.sigma_max,
        )
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        regularity, init_chol, sigma_min, sigma_max = aux
        return cls(
            regularity=regularity,
            init_chol=init_chol,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
        )

    @property
    def D(self):
        return self.regularity + 1

    def _clamp_pos(self, x, xmin, xmax):
        return jnp.clip(x, xmin, xmax)

    def matrices(self, lmbda, sigma):
        """
        Build (F, L, Q) for a q-times integrated Wiener process.

        The length-scale parameter is accepted for API compatibility with
        MaternComponent, but pure IWP/IBM has no mean-reversion parameter.
        """
        lmbda = jnp.reshape(jnp.asarray(lmbda), ())
        sigma = jnp.reshape(jnp.asarray(sigma), ())
        dtype = jnp.result_type(lmbda, sigma)
        D = self.D

        sigma = self._clamp_pos(sigma.astype(dtype), self.sigma_min, self.sigma_max)

        F = jnp.zeros((D, D), dtype=dtype)
        if D > 1:
            F = F.at[:-1, 1:].set(jnp.eye(D - 1, dtype=dtype))

        if self.init_chol:
            L = jnp.zeros((D, 1), dtype=dtype).at[-1, 0].set(sigma)
            Q = jnp.eye(1, dtype=dtype)
        else:
            L = (
                jnp.zeros((D, 1), dtype=dtype)
                .at[-1, 0]
                .set(jnp.asarray(1.0, dtype=dtype))
            )
            Q = jnp.square(sigma)

        return F, L, Q
