"""
Allen-Cahn Equation — Simulation Data Generator
================================================
Produces two simulation datasets for the Allen-Cahn PDE:

    u_t = epsilon^2 * u_xx  +  5*(u - u^3)  +  f(x,t)

with epsilon^2 = 0.0001, periodic BCs on x ∈ [-1, 1).

In CoDyna form the nonlinear term is the latent force:

    u_t = epsilon^2 * u_xx  +  5*u  -  eta(x,t)

where:
    eta(x, t) = 5 * u^3(x, t)

The GP-SDE smoother recovers eta without being told the cubic law.
A polynomial library Theta = [1, u, u^2, u^3] built from the recovered
state should identify the active term as 5*u^3 via sparse regression.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PDE ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Steady states (u_t = 0, 1D, no forcing):
    epsilon^2 * u_xx + 5*(u - u^3) = 0
    Homogeneous solutions: u = 0 (unstable), u = ±1 (stable)

Energy functional (Ginzburg-Landau):
    E[u] = integral [ (epsilon^2/2)*|u_x|^2  +  (5/4)*(1 - u^2)^2 ] dx
    Allen-Cahn is gradient flow of E; E is non-increasing in time.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
NUMERICAL METHOD: Fourier pseudo-spectral IMEX
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Represent u in Fourier space: u(x,t) = sum_k û_k(t) exp(ikx)

Diffusion in Fourier space:  epsilon^2 u_xx  →  L_k * û_k,  L_k = -eps2 * k^2

Time scheme (Crank-Nicolson on diffusion, Forward Euler on reaction+forcing):

    (1 - dt/2 * L_k) û_k^{n+1} = (1 + dt/2 * L_k) û_k^n + dt * N̂_k^n

where N^n = 5*(u^n - (u^n)^3) + f(x, t^n) is evaluated in physical space.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET SECTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Section 1 — Identification  (N_x=512, N_t=201, t ∈ [0,1])
    IC:      u(x,0) = x^2 * cos(pi*x)      (standard Allen-Cahn benchmark IC)
    Forcing: f = 0
    Meas:    u_meas = u + 5% RMS Gaussian noise  (seed=42)
    Target:  eta = 5 * u^3

Section 2 — Prognosis  (same grid)
    IC:      u(x,0) = 0                     (zero — entirely different regime)
    Forcing: f(x,t) = x^2 * cos(pi * x * t)  (OOD — never seen during training)
    No measurement noise — clean ground truth for out-of-distribution evaluation.
    Target:  eta = 5 * u^3

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CSV COLUMNS (wide format — one row per (x, t) point, N_x*N_t = 102 912 rows)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    t_idx, x_idx    — integer grid indices
    t, x            — coordinate values

    id_u            — true solution u(x,t)              (identification)
    id_u_t          — du/dt  (np.gradient on clean u)   (identification)
    id_u_x          — du/dx                             (identification)
    id_u_xx         — d^2u/dx^2                         (identification)
    id_eta          — latent force  5*u^3               (identification)
    id_u_meas       — noisy measurement (5% noise)      (identification)

    prog_u          — true solution u(x,t)              (prognosis)
    prog_u_t        — du/dt                             (prognosis)
    prog_u_x        — du/dx                             (prognosis)
    prog_u_xx       — d^2u/dx^2                         (prognosis)
    prog_eta        — latent force  5*u^3               (prognosis)
    prog_f          — external forcing  x^2*cos(pi*x*t) (prognosis)
"""

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# Shared configuration
# ==============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Grid
N_x = 512
N_t = 201
t_vec = np.linspace(0.0, 1.0, N_t)  # (N_t,)  t ∈ [0, 1]
x_vec = np.linspace(-1.0, 1.0, N_x, endpoint=False)  # (N_x,)  x ∈ [-1, 1)
dt = float(t_vec[1] - t_vec[0])  # 0.005
dx = float(x_vec[1] - x_vec[0])  # 2/512 ≈ 0.00391

# PDE parameters
EPS2 = 1.0e-4
DOMAIN_LENGTH = 2.0  # x ∈ [-1, 1)

# Precompute Fourier wavenumbers and IMEX factors (shared across both sections)
_k = 2.0 * np.pi * np.fft.fftfreq(N_x, d=DOMAIN_LENGTH / N_x)  # angular wavenumbers
_L_k = -EPS2 * _k**2  # diffusion eigenvalues
_denom = 1.0 - 0.5 * dt * _L_k  # CN denominator
_numer_lin = 1.0 + 0.5 * dt * _L_k  # CN linear numerator


# ==============================================================================
# Fourier pseudo-spectral IMEX solver
# ==============================================================================


def _simulate_imex(u0: np.ndarray, forcing_fn=None) -> np.ndarray:
    """
    Simulate the Allen-Cahn PDE on the module-level grid using Fourier IMEX.

    PDE:
        u_t = EPS2 * u_xx + 5*(u - u^3) + f(x,t)

    Scheme:
        CN on diffusion (implicit), Forward Euler on 5*(u-u^3)+f (explicit).

    Parameters
    ----------
    u0 : (N_x,) array — initial condition
    forcing_fn : callable(x, t) -> (N_x,) array, or None for f=0

    Returns
    -------
    u_sim : (N_x, N_t) array
    """
    if forcing_fn is None:

        def forcing_fn(x, t):
            return np.zeros_like(x)

    u_sim = np.zeros((N_x, N_t), dtype=np.float64)
    u_sim[:, 0] = u0
    u_hat = np.fft.fft(u0)

    for n in range(N_t - 1):
        u_n = np.fft.ifft(u_hat).real
        f_n = forcing_fn(x_vec, float(t_vec[n]))
        nonlinear = 5.0 * (u_n - u_n**3) + f_n
        nonlinear_hat = np.fft.fft(nonlinear)
        u_hat = (_numer_lin * u_hat + dt * nonlinear_hat) / _denom
        u_sim[:, n + 1] = np.fft.ifft(u_hat).real

    return u_sim


# ==============================================================================
# Section 1 — Identification dataset
#   IC:      u(x,0) = x^2 * cos(pi*x)
#   Forcing: f = 0
#   Meas:    noisy u  (5% Gaussian on RMS)
# ==============================================================================

u0_id = x_vec**2 * np.cos(np.pi * x_vec)
u_id = _simulate_imex(u0_id)
eta_id = 5.0 * u_id**3

# One fixed measurement realization belongs to the dataset itself. All
# downstream methods and experimental seeds consume this same array.
measurement_noise_sigma = 0.05 * float(np.sqrt(np.mean(u_id**2)))
measurement_rng = np.random.default_rng(SEED)
u_id_meas = u_id + measurement_rng.normal(
    0.0, measurement_noise_sigma, size=u_id.shape
)


# ==============================================================================
# Section 2 — Prognosis dataset
#   IC:      u(x,0) = 0
#   Forcing: f(x,t) = x^2 * cos(pi * x * t)   — OOD, never seen during training
#   No measurement noise — clean ground truth for OOD evaluation
# ==============================================================================


def _f_prog(x: np.ndarray, t: float) -> np.ndarray:
    return x**2 * np.cos(np.pi * x * t)


u0_prog = np.zeros(N_x)
u_prog = _simulate_imex(u0_prog, forcing_fn=_f_prog)
eta_prog = 5.0 * u_prog**3

# Precompute forcing grid (N_x, N_t) for CSV / plotting
_T_grid, _X_grid = np.meshgrid(t_vec, x_vec)  # both (N_x, N_t)
f_prog_grid = _X_grid**2 * np.cos(np.pi * _X_grid * _T_grid)


# ==============================================================================
# CSV export
# ==============================================================================


def to_dataframe():
    """
    Returns a wide-format DataFrame with one row per (x, t) point.

    Shape: (N_x * N_t, 10) = (102 912, 10)
    """
    import pandas as pd

    t_idx_grid, x_idx_grid = np.meshgrid(np.arange(N_t), np.arange(N_x), indexing="xy")
    t_grid, x_grid = np.meshgrid(t_vec, x_vec, indexing="xy")

    return pd.DataFrame(
        {
            "t_idx": t_idx_grid.ravel().astype(int),
            "x_idx": x_idx_grid.ravel().astype(int),
            "t": t_grid.ravel(),
            "x": x_grid.ravel(),
            # --- Identification ---
            "id_u": u_id.ravel(),
            "id_eta": eta_id.ravel(),
            "id_u_meas": u_id_meas.ravel(),
            # --- Prognosis ---
            "prog_u": u_prog.ravel(),
            "prog_eta": eta_prog.ravel(),
            "prog_f": f_prog_grid.ravel(),
        }
    )


def save_csv(path: str = "allen_cahn.csv") -> None:
    """Save the wide-format dataset to CSV."""
    to_dataframe().to_csv(path, index=False)
    print(f"Saved {path}  ({N_x * N_t} rows x 10 columns)")


# ==============================================================================
# Visualization
# ==============================================================================


def _heatmap(ax, field, title, vmin=None, vmax=None, cmap="Spectral"):
    im = ax.imshow(
        field,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        extent=[t_vec[0], t_vec[-1], x_vec[0], x_vec[-1]],
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("t", fontsize=10)
    ax.set_ylabel("x", fontsize=10)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _plot_section(fields, titles, suptitle, save_fig_as=None):
    """Plot a row of heatmaps, each panel auto-scaled independently."""
    n = len(fields)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4))
    fig.suptitle(suptitle, fontsize=13)
    for ax, field, title in zip(axes, fields, titles):
        _heatmap(ax, field, title)
    plt.tight_layout()
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=150, bbox_inches="tight")


def plot_true_states(save_fig_as_id: str = None, save_fig_as_prog: str = None) -> None:
    """
    Plot ground-truth fields for both sections as heatmap panels.

    Identification: u | eta
    Prognosis:      u | eta | f
    """
    _plot_section(
        fields=[u_id, eta_id],
        titles=[r"$u(x,t)$", r"$\eta = 5u^3$"],
        suptitle=(
            r"Section 1: Identification — $u_t = \varepsilon^2 u_{xx} + 5u - \eta$,"
            r"  $u(x,0)=x^2\cos(\pi x)$,  $f=0$"
        ),
        save_fig_as=save_fig_as_id,
    )
    _plot_section(
        fields=[u_prog, eta_prog, f_prog_grid],
        titles=[r"$u(x,t)$", r"$\eta = 5u^3$", r"$f(x,t)=x^2\cos(\pi x t)$"],
        suptitle=(
            r"Section 2: Prognosis — $u_t = \varepsilon^2 u_{xx} + 5u - \eta + f$,"
            r"  $u(x,0)=0$,  $f=x^2\cos(\pi x t)$"
        ),
        save_fig_as=save_fig_as_prog,
    )
    plt.show()


# ==============================================================================
# CLI entry point
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Allen-Cahn PDE data generator (Fourier pseudo-spectral IMEX)"
    )
    parser.add_argument(
        "--plot-id",
        default="",
        help="Filename to save identification heatmap plot (blank = don't save)",
    )
    parser.add_argument(
        "--plot-prog",
        default="",
        help="Filename to save prognosis heatmap plot (blank = don't save)",
    )
    parser.add_argument(
        "--csv",
        default="",
        help="Path to save CSV dataset (blank = don't save)",
    )
    args = parser.parse_args()

    plot_true_states(
        save_fig_as_id=args.plot_id or None,
        save_fig_as_prog=args.plot_prog or None,
    )

    if args.csv:
        save_csv(args.csv)
