from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
from jax.tree_util import register_pytree_node_class

from codyna.library.components.iwp import IWPComponent
from codyna.library.components.matern import MaternComponent


Component = Union[MaternComponent, IWPComponent]


def safe_solve(A: jnp.ndarray, B: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    """Solve A X = B with a pseudo-inverse fallback for ill-conditioned systems."""
    c = jnp.linalg.cond(A)
    bad = jnp.logical_or(~jnp.isfinite(c), c > 1.0 / eps)

    def solve_good(_):
        return jnp.linalg.solve(A, B)

    def solve_bad(_):
        return jnp.linalg.pinv(A, rcond=eps) @ B

    return jax.lax.cond(bad, solve_bad, solve_good, operand=None)


def symmetrize_and_jitter(M: jnp.ndarray, eps: float = 1e-12) -> jnp.ndarray:
    """Enforce symmetry and add tiny diagonal jitter for numerical safety."""
    M = 0.5 * (M + jnp.swapaxes(M, -1, -2))
    return M + eps * jnp.eye(M.shape[-1], dtype=M.dtype)


def discretize_lti_van_loan(
    dt: float,
    F: jnp.ndarray,
    L: Optional[jnp.ndarray] = None,
    Qc: Optional[jnp.ndarray] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Exact Van Loan discretization using matrix exponential block method."""
    F = jnp.asarray(F)
    n = F.shape[0]
    dtype_out = F.dtype

    if L is None:
        L = jnp.eye(n, dtype=dtype_out)
    else:
        L = jnp.asarray(L, dtype=dtype_out)

    l = L.shape[-1]
    if Qc is None:
        Qc = jnp.zeros((l, l), dtype=dtype_out)
    else:
        Qc = jnp.asarray(Qc, dtype=dtype_out)

    # Promote to float64 for the matrix exponential (essential for gradients)
    F64 = F.astype(jnp.float64)
    L64 = L.astype(jnp.float64)
    Qc64 = Qc.astype(jnp.float64)

    Q_cont = L64 @ Qc64 @ L64.T

    zero = jnp.zeros((n, n), dtype=jnp.float64)
    M = (
        jnp.block(
            [
                [-F64, Q_cont],
                [zero, F64.T],
            ]
        )
        * dt
    )

    eM = jsp_linalg.expm(M)

    top_right = eM[:n, n:]
    bottom_right = eM[n:, n:]

    A64 = bottom_right.T
    Qd64 = A64 @ top_right

    # Symmetrise to maintain PSD property
    Qd64 = 0.5 * (Qd64 + Qd64.T)

    return A64.astype(dtype_out), Qd64.astype(dtype_out)


@register_pytree_node_class
@dataclass(frozen=True)
class ComponentLibrary:
    """
    CoDyna Component Library optimized for JAX Pytrees.
    Combines independent latent GP components into a global state-space model.
    """

    components: Tuple[Component, ...]
    dt: float
    component_type: str = "matern"

    def tree_flatten(self):
        # Register components and dt as children so JAX handles them as dynamic arrays
        children = (self.components, self.dt)
        aux_data = {"component_type": self.component_type}
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, **aux_data)

    @classmethod
    def from_regularities(
        cls,
        regularities: Sequence[int],
        dt: float,
        component_type: str = "matern",
        **gc_kwargs,
    ):
        """Factory method to create a library from a list of order integers."""
        normalized_type = component_type.lower()
        if normalized_type in ("matern", "matérn"):
            component_cls = MaternComponent
            canonical_type = "matern"
        elif normalized_type in ("iwp", "integrated_wiener", "ibm"):
            component_cls = IWPComponent
            canonical_type = "iwp"
        else:
            raise ValueError(
                "component_type must be one of 'matern', 'iwp', "
                "'integrated_wiener', or 'ibm'."
            )

        # Force init_chol=True as per CoDyna stability standards
        comps = tuple(
            component_cls(
                regularity=int(r),
                init_chol=True,
                **gc_kwargs,
            )
            for r in regularities
        )
        return cls(
            components=comps,
            dt=float(dt),
            component_type=canonical_type,
        )

    def compose_blocks(
        self,
        lmbdas: Sequence[jnp.ndarray],
        sigmas: Sequence[jnp.ndarray],
        cholesky_noise_factor: jnp.ndarray,
        eps: float = 1e-12,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Builds global F, L, and Q matrices with Diffusion Coupling."""
        Lcorr = jnp.asarray(cholesky_noise_factor)
        C = Lcorr @ Lcorr.T

        # Normalize C to a valid correlation matrix (diagonals = 1)
        d = jnp.clip(jnp.diag(C), eps)
        inv_sqrt_d = jax.lax.rsqrt(d)
        C = (inv_sqrt_d[:, None] * C) * inv_sqrt_d[None, :]
        C = 0.5 * (C + C.T)

        # Collect blocks from individual Pytree components
        all_mats = [
            comp.matrices(l, s) for comp, l, s in zip(self.components, lmbdas, sigmas)
        ]
        F_blocks = [m[0] for m in all_mats]
        L_blocks = [m[1] for m in all_mats]

        F_block = jsp_linalg.block_diag(*F_blocks)
        L_block = jsp_linalg.block_diag(*L_blocks)

        # Build Coupled Diffusion Covariance
        Q_block = symmetrize_and_jitter(C, eps=eps)

        return F_block, Q_block, L_block

    def get_discretized_composition(
        self,
        lmbdas: Sequence[jnp.ndarray],
        sigmas: Sequence[jnp.ndarray],
        cholesky_noise_factor: jnp.ndarray,
        dt: Optional[float] = None,
        eps: float = 1e-12,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """End-to-end pipeline: Parameters -> Continuous Blocks -> Discrete (A, Qd)."""
        actual_dt = self.dt if dt is None else dt

        F_block, Qc_block, L_block = self.compose_blocks(
            lmbdas=lmbdas,
            sigmas=sigmas,
            cholesky_noise_factor=cholesky_noise_factor,
            eps=eps,
        )

        return discretize_lti_van_loan(
            dt=float(actual_dt),
            F=F_block,
            L=L_block,
            Qc=Qc_block,
        )
