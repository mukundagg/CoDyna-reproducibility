"""
Lotka-Volterra Predator-Prey — Simulation Data Generator
=========================================================
Produces two simulation datasets for the externally driven Lotka-Volterra system:

    dH/dt =  a1*H  -  a2*H*L  +  f_x(t)       (prey)
    dL/dt = -b1*L  +  b2*H*L  +  f_y(t)       (predator)

System parameters (fitted to Hudson Bay lynx-hare fur data 1900-1920, Math636/SDSU):
    a1 = 0.4807    prey birth rate            (yr^-1)
    a2 = 0.02482   predation rate             (yr^-1 per 1000 predators)
    b1 = 0.9272    predator death rate        (yr^-1)
    b2 = 0.02756   prey-to-predator yield     (yr^-1 per 1000 prey)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STATE-SPACE ANALYSIS (unforced system,  f_x = f_y = 0)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Equilibria  (set dH/dt = dL/dt = 0):
───────────────────────────────────────────────────────────────────────────────
  E0  Trivial:      (H_e, L_e) = (0, 0)
  E*  Non-trivial:  (H_e, L_e) = (b1/b2, a1/a2) ≈ (33.6, 19.4)  [thousands]

  Derivation:
    dH/dt = 0  →  H(a1 - a2*L) = 0  →  H=0  or  L = a1/a2
    dL/dt = 0  →  L(-b1 + b2*H) = 0  →  L=0  or  H = b1/b2

Jacobian at general (H, L):
───────────────────────────────────────────────────────────────────────────────
    J(H,L) = [[ a1 - a2*L ,   -a2*H  ],
              [   b2*L    ,  -b1 + b2*H ]]

Stability at E0 = (0, 0):
───────────────────────────────────────────────────────────────────────────────
    J(0,0) = diag(a1, -b1)
    Eigenvalues:  λ1 = +a1 > 0,   λ2 = -b1 < 0   →  SADDLE (unstable)

    Physical meaning: extinction is an unstable equilibrium.  Any initial
    condition with H>0, L>0 diverges away from (0,0) — both species survive.

Stability at E* = (b1/b2, a1/a2):
───────────────────────────────────────────────────────────────────────────────
    Substituting H_e = b1/b2, L_e = a1/a2:
        a1 - a2*L_e = a1 - a1 = 0
       -b1 + b2*H_e = -b1 + b1 = 0

    J(H_e,L_e) = [[     0    ,  -a2*H_e ],
                  [  b2*L_e  ,     0    ]]

    Characteristic equation:  λ^2 + (a2*H_e)(b2*L_e) = 0
                               λ^2 + a1*b1 = 0
    Eigenvalues:  λ = ±i*sqrt(a1*b1) ≈ ±0.668 i   →  CENTER (purely imaginary)

    Implications:
      • E* is a center: the linearised system predicts closed orbits around E*.
      • The full nonlinear system is also a center (Hamiltonian / conservative).
      • No damping → orbits are neutrally stable (amplitude depends on I.C.).

Natural oscillation period (unforced):
───────────────────────────────────────────────────────────────────────────────
    ω  = sqrt(a1 * b1) ≈ 0.668  rad/yr
    T_osc = 2π / ω ≈ 9.4 years   (consistent with ~12 yr Hudson Bay cycle;
                                   the real period is longer because the orbit
                                   swings far from E* where the linear approx
                                   underestimates the period)

First integral (conserved Hamiltonian):
───────────────────────────────────────────────────────────────────────────────
    V(H, L) = b2*H - b1*ln(H) + a2*L - a1*ln(L) = constant

    Each level set of V is one closed orbit in the (H, L) phase plane.
    Forcing breaks this conservation → phase-portrait becomes a non-closed curve.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
LATENT FORCES (targets for HBSR identification)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Rewrite EOMs exposing the nonlinear interaction terms:

    dH/dt =  a1*H  -  eta_H(t)  +  f_x(t)
    dL/dt = -b1*L  +  eta_L(t)  +  f_y(t)

where:
    eta_H(t) = a2 * H(t) * L(t)   [predation loss on prey]
    eta_L(t) = b2 * H(t) * L(t)   [conversion gain for predator]

Note:  eta_L = (b2/a2) * eta_H  —  both are the same monomial H*L, scaled.
The HBSR polynomial library built from (H, L) should independently discover
the `H*L` term for both latents with recovered weights ≈ a2 and b2.

This is the direct analogue of  eta = alpha*q^3  in the Duffing oscillator.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DATASET SECTIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Section 1 — Identification  (T = 40 yr,  dt = 0.01 yr,  N = 4000 steps)
    Forcing: shared seasonal + OU environmental driver, split into f_x and f_y
             with independent OU residuals per species.
    Measurements: noisy H + noisy L (5% Gaussian noise on RMS) + clean f_x, f_y.
    Used for: GP-SDE smoother training + HBSR mapper fitting.

Section 2 — Prognosis  (same T, dt, N)
    Forcing: amplitude-ramped sinusoidal sweep at periods not present in the
             identification forcing (P_prog_x=3 yr, P_prog_y=4 yr vs P_season=1 yr).
    Entirely OOD — never seen during training.
    No measurement noise — clean ground-truth for out-of-distribution evaluation.
"""

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter

# Savitzky-Golay parameters for derivative estimation from noisy measurements
# window=51 spans 0.5 yr — large enough to suppress 5% noise before differentiation
# while still resolving the ~9.4 yr oscillation period (window << T_osc)
SG_WINDOW = 51  # must be odd; spans 0.5 yr at dt=0.01
SG_POLY = 3  # polynomial order

# ==============================================================================
# Shared configuration
# ==============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Time grid (years)
dt = 0.01
T = 40.0
t_vec = np.arange(0, T, dt)
N = len(t_vec)

# System parameters (Math636 / SDSU — fitted to Hudson Bay lynx-hare data)
a1 = 0.4807  # prey birth rate           (yr^-1)
a2 = 0.02482  # predation rate            (yr^-1 per 1000 predators)
b1 = 0.9272  # predator death rate       (yr^-1)
b2 = 0.02756  # conversion efficiency     (yr^-1 per 1000 prey)

# Non-trivial equilibrium (analytical)
H_e = b1 / b2  # ≈ 33.6  thousands of hares
L_e = a1 / a2  # ≈ 19.4  thousands of lynx

# Natural oscillation frequency and period (from purely imaginary eigenvalues at E*)
omega_nat = np.sqrt(a1 * b1)  # ≈ 0.668 rad/yr
T_osc = 2.0 * np.pi / omega_nat  # ≈ 9.4 yr

# Initial conditions (from 1900 Hudson Bay data, Math636 Table)
H0 = 30.0  # thousands of hares
L0 = 4.0  # thousands of lynx


# ==============================================================================
# Helper: exact OU discretisation
# ==============================================================================


def _ou_exact(
    N: int, dt: float, lam: float, sigma: float, u0: float = 0.0
) -> np.ndarray:
    """
    Exact (unconditionally stable) discretisation of the Ornstein-Uhlenbeck process:
        du = -lam*u dt + sigma*dW

    Transition density:
        u_{k+1} | u_k  ~  N( exp(-lam*dt)*u_k,  sigma^2*(1 - exp(-2*lam*dt)) / (2*lam) )

    This is exact regardless of dt — no Euler approximation error.
    Stationary variance: sigma^2 / (2*lam).
    """
    a = np.exp(-lam * dt)
    var = (sigma**2) * (1.0 - a**2) / (2.0 * lam)
    std = np.sqrt(var)
    u = np.empty(N)
    u[0] = u0
    for k in range(N - 1):
        u[k + 1] = a * u[k] + std * np.random.randn()
    return u


# ==============================================================================
# RK4 integrator
# ==============================================================================


def _rk4_simulate(
    f_x_interp: interp1d,
    f_y_interp: interp1d,
    H0: float = H0,
    L0: float = L0,
) -> np.ndarray:
    """
    4th-order Runge-Kutta integration of the driven Lotka-Volterra system.

    EOM at each step:
        dH/dt =  a1*H - a2*H*L + f_x(t)
        dL/dt = -b1*L + b2*H*L + f_y(t)

    RK4 scheme (per step from t_k to t_{k+1}):
        k1 = f(t_k,          HL_k)
        k2 = f(t_k + dt/2,   HL_k + dt/2 * k1)
        k3 = f(t_k + dt/2,   HL_k + dt/2 * k2)
        k4 = f(t_k + dt,     HL_k + dt   * k3)
        HL_{k+1} = HL_k + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    A positivity floor is applied only after each complete RK4 step (not inside
    the substages) to preserve the smoothness of the ODE right-hand side.
    With the chosen parameters and forcing amplitudes this floor never activates
    for the provided initial conditions.

    Returns x of shape (N, 6):
        col 0: H        — prey population
        col 1: dH_dt    — prey rate  (from EOM at arrived state)
        col 2: L        — predator population
        col 3: dL_dt    — predator rate  (from EOM at arrived state)
        col 4: eta_H    — a2 * H * L  (latent predation force on prey)
        col 5: eta_L    — b2 * H * L  (latent conversion force on predator)
    """

    def eom(t: float, HL: np.ndarray) -> np.ndarray:
        H, L = HL
        fx = float(f_x_interp(t))
        fy = float(f_y_interp(t))
        dH = a1 * H - a2 * H * L + fx
        dL = -b1 * L + b2 * H * L + fy
        return np.array([dH, dL], dtype=float)

    x = np.zeros((N, 6), dtype=float)
    HL = np.array([H0, L0], dtype=float)

    for k in range(N):
        tk = t_vec[k]
        H_k, L_k = HL

        # Store current-step values
        fx_k = float(f_x_interp(tk))
        fy_k = float(f_y_interp(tk))
        dH_k = a1 * H_k - a2 * H_k * L_k + fx_k
        dL_k = -b1 * L_k + b2 * H_k * L_k + fy_k

        x[k, 0] = H_k
        x[k, 1] = dH_k
        x[k, 2] = L_k
        x[k, 3] = dL_k
        x[k, 4] = a2 * H_k * L_k  # eta_H
        x[k, 5] = b2 * H_k * L_k  # eta_L

        if k < N - 1:
            k1 = eom(tk, HL)
            k2 = eom(tk + dt / 2.0, HL + (dt / 2.0) * k1)
            k3 = eom(tk + dt / 2.0, HL + (dt / 2.0) * k2)
            k4 = eom(tk + dt, HL + dt * k3)
            HL = HL + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            # Physical positivity: populations cannot be negative
            HL = np.maximum(HL, 0.0)

    return x


# ==============================================================================
# Section 1 — Identification dataset
#   Forcing: shared seasonal + OU environmental driver E(t), split into
#            f_x(t) = c_x*E(t) + eps_x(t)
#            f_y(t) = c_y*E(t) + eps_y(t)
#            where eps_x, eps_y are independent OU residuals per species.
#   Measurements: noisy H, noisy L (5% Gaussian noise) + clean f_x, f_y
# ==============================================================================

# Shared environmental driver: seasonal sinusoid + OU weather noise
A_season = 1.5  # seasonal amplitude  (thousands/yr)
P_season = 1.0  # seasonal period     (1 year)
phi_E = np.pi / 3.0  # phase offset

u_weather_id = _ou_exact(N, dt, lam=2.4, sigma=0.40, u0=0.0)
E_id = A_season * np.sin(2.0 * np.pi * t_vec / P_season + phi_E) + u_weather_id

# Per-species independent OU residuals
eps_x_id = _ou_exact(N, dt, lam=1.0, sigma=0.15, u0=0.0)
eps_y_id = _ou_exact(N, dt, lam=1.0, sigma=0.15, u0=0.0)

# Coupling coefficients: prey more sensitive to the environment than predator
c_x, c_y = 0.8, 0.5

f_x_id = c_x * E_id + eps_x_id
f_y_id = c_y * E_id + eps_y_id

f_x_id_interp = interp1d(
    t_vec,
    f_x_id,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)
f_y_id_interp = interp1d(
    t_vec,
    f_y_id,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)

# Ground-truth trajectory
x_id = _rk4_simulate(f_x_id_interp, f_y_id_interp)
eta_H_id = x_id[:, 4]
eta_L_id = x_id[:, 5]

# Noisy measurements (5% Gaussian on RMS of each population signal)
noise_std_H_id = 0.05 * np.std(x_id[:, 0])
noise_std_L_id = 0.05 * np.std(x_id[:, 2])
H_meas_id = x_id[:, 0] + np.random.randn(N) * noise_std_H_id
L_meas_id = x_id[:, 2] + np.random.randn(N) * noise_std_L_id

# SG derivative estimates from noisy measurements (what you'd have in reality)
dH_dt_meas_id = savgol_filter(H_meas_id, SG_WINDOW, SG_POLY, deriv=1, delta=dt)
dL_dt_meas_id = savgol_filter(L_meas_id, SG_WINDOW, SG_POLY, deriv=1, delta=dt)

# Stacked observation array: (N, 4) — [H_meas, L_meas, f_x, f_y]
y_id = np.column_stack([H_meas_id, L_meas_id, f_x_id, f_y_id])


# ==============================================================================
# Section 2 — Prognosis dataset
#   Forcing: sinusoidal chirp (0.5 -> 3 Hz, ramped amplitude) — OOD.
#   No measurement noise — clean ground-truth for OOD evaluation.
# ==============================================================================

# Ramp: amplitude grows linearly from 40% to 100% over the full duration
ramp = 0.4 + 0.6 * t_vec / T

A_prog = 2.5  # peak forcing amplitude (thousands/yr)
P_prog_x = 3.0  # prey forcing period    (years) — OOD vs P_season=1 yr
P_prog_y = 4.0  # predator forcing period (years) — OOD

f_x_prog = ramp * A_prog * np.sin(2.0 * np.pi * t_vec / P_prog_x)
f_y_prog = ramp * A_prog * 0.6 * np.sin(2.0 * np.pi * t_vec / P_prog_y + np.pi / 4.0)

f_x_prog_interp = interp1d(
    t_vec,
    f_x_prog,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)
f_y_prog_interp = interp1d(
    t_vec,
    f_y_prog,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)

# Ground-truth trajectory
x_prog = _rk4_simulate(f_x_prog_interp, f_y_prog_interp)
eta_H_prog = x_prog[:, 4]
eta_L_prog = x_prog[:, 5]


# ==============================================================================
# CSV database export
# ==============================================================================


def to_dataframe():
    """
    Returns a wide-format DataFrame with all simulation data.

    Columns:
        t              — time (years)

        id_H           — prey population                           (identification)
        id_dH_dt       — prey rate  dH/dt  (true, from RK4)       (identification)
        id_L           — predator population                       (identification)
        id_dL_dt       — predator rate  dL/dt  (true, from RK4)   (identification)
        id_eta_H       — latent force  eta_H = a2*H*L             (identification)
        id_eta_L       — latent force  eta_L = b2*H*L             (identification)
        id_f_x         — prey external forcing                     (identification)
        id_f_y         — predator external forcing                 (identification)
        id_H_meas      — noisy prey measurement  (5% noise)       (identification)
        id_L_meas      — noisy predator measurement                (identification)
        id_dH_dt_meas  — SG derivative of H_meas (window=11,p=3)  (identification)
        id_dL_dt_meas  — SG derivative of L_meas (window=11,p=3)  (identification)

        prog_H         — prey population                    (prognosis)
        prog_dH_dt     — prey rate  dH/dt                  (prognosis)
        prog_L         — predator population                (prognosis)
        prog_dL_dt     — predator rate  dL/dt              (prognosis)
        prog_eta_H     — latent force  eta_H = a2*H*L      (prognosis)
        prog_eta_L     — latent force  eta_L = b2*H*L      (prognosis)
        prog_f_x       — prey external forcing              (prognosis)
        prog_f_y       — predator external forcing          (prognosis)
    """
    import pandas as pd

    return pd.DataFrame(
        {
            "t": t_vec,
            "id_H": x_id[:, 0],
            "id_dH_dt": x_id[:, 1],
            "id_L": x_id[:, 2],
            "id_dL_dt": x_id[:, 3],
            "id_eta_H": eta_H_id,
            "id_eta_L": eta_L_id,
            "id_f_x": f_x_id,
            "id_f_y": f_y_id,
            "id_H_meas": H_meas_id,
            "id_L_meas": L_meas_id,
            "id_dH_dt_meas": dH_dt_meas_id,
            "id_dL_dt_meas": dL_dt_meas_id,
            "prog_H": x_prog[:, 0],
            "prog_dH_dt": x_prog[:, 1],
            "prog_L": x_prog[:, 2],
            "prog_dL_dt": x_prog[:, 3],
            "prog_eta_H": eta_H_prog,
            "prog_eta_L": eta_L_prog,
            "prog_f_x": f_x_prog,
            "prog_f_y": f_y_prog,
        }
    )


def save_csv(path: str = "lotka_volterra.csv"):
    """Save the simulation database to a CSV file."""
    to_dataframe().to_csv(path, index=False)
    print(f"Saved {path}  ({N} rows x 20 columns)")


# ==============================================================================
# Visualization
# ==============================================================================


def _plot_section(x_sim, f_x, f_y, eta_H, eta_L, title, color, save_fig_as=None):
    """Plot time series for all signals in one section."""
    labels = [
        r"$H$ (prey, thousands)",
        r"$\dot{H}$ (prey rate)",
        r"$L$ (predator, thousands)",
        r"$\dot{L}$ (predator rate)",
        r"$\eta_H = a_2 H L$  (predation force)",
        r"$\eta_L = b_2 H L$  (conversion force)",
        r"$f_x(t)$  (prey forcing)",
        r"$f_y(t)$  (predator forcing)",
    ]
    signals = [
        x_sim[:, 0],
        x_sim[:, 1],
        x_sim[:, 2],
        x_sim[:, 3],
        eta_H,
        eta_L,
        f_x,
        f_y,
    ]
    n = len(labels)
    fig, axes = plt.subplots(n, 1, figsize=(12, 3 * n), sharex=True)
    fig.suptitle(title, fontsize=13, y=0.998)
    for ax, label, y in zip(axes, labels, signals):
        ax.plot(t_vec, y, color=color, lw=0.8)
        ax.set_ylabel(label, fontsize=10, labelpad=0)
        ax.yaxis.set_label_coords(-0.075, 0.5)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (years)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.997])
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=150, bbox_inches="tight")


def _plot_derivative_comparison(save_fig_as=None):
    """
    Two-panel comparison of true vs SG-estimated derivatives for the ID section.
    Overlays dH_dt_true (solid) and dH_dt_meas (dashed) on the same axes,
    and likewise for dL_dt, so accuracy of SG can be assessed visually.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    fig.suptitle(
        "SG Derivative Accuracy — Identification Section\n"
        f"(SG window={SG_WINDOW}, polyorder={SG_POLY})",
        fontsize=12,
    )

    axes[0].plot(t_vec, x_id[:, 1], color="steelblue", lw=1.0, label=r"$\dot{H}$ true")
    axes[0].plot(
        t_vec,
        dH_dt_meas_id,
        color="steelblue",
        lw=0.8,
        ls="--",
        alpha=0.8,
        label=r"$\dot{H}$ SG",
    )
    axes[0].set_ylabel(r"$\dot{H}$  (prey rate)", fontsize=10)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_vec, x_id[:, 3], color="darkorange", lw=1.0, label=r"$\dot{L}$ true")
    axes[1].plot(
        t_vec,
        dL_dt_meas_id,
        color="darkorange",
        lw=0.8,
        ls="--",
        alpha=0.8,
        label=r"$\dot{L}$ SG",
    )
    axes[1].set_ylabel(r"$\dot{L}$  (predator rate)", fontsize=10)
    axes[1].set_xlabel("Time (years)", fontsize=11)
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=150, bbox_inches="tight")


def _plot_phase_portrait(save_fig_as=None):
    """
    Phase portrait H(t) vs L(t) for both sections.

    Unforced system:  level curves of V(H,L) = b2*H - b1*ln(H) + a2*L - a1*ln(L)
                      are closed orbits around E* = (H_e, L_e).
    Forced system:    the conserved quantity is broken; trajectories form a
                      non-closed curve that drifts around E*.

    The equilibrium E* is marked with a cross.  Its location separates the phase
    plane into four quadrants that drive the classic oscillatory cycle:
        H high, L low  →  predators grow  →  H falls
        H low,  L high →  predators die   →  L falls
        H low,  L low  →  prey recover    →  H rises
        H high, L low  →  cycle repeats
    """
    # Compute unforced level-set orbit through (H0, L0) for reference
    V0 = b2 * H0 - b1 * np.log(H0) + a2 * L0 - a1 * np.log(L0)
    H_grid = np.linspace(1.0, 90.0, 500)
    L_grid = np.linspace(1.0, 90.0, 500)
    HH, LL = np.meshgrid(H_grid, L_grid)
    VV = b2 * HH - b1 * np.log(HH) + a2 * LL - a1 * np.log(LL)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Phase Portrait: Prey  H(t)  vs  Predator  L(t)", fontsize=13)

    sections = [
        (axes[0], x_id, "steelblue", "Section 1: Identification (OU + seasonal)"),
        (axes[1], x_prog, "darkorange", "Section 2: Prognosis (ramped sinusoidal)"),
    ]

    for ax, x_sim, color, sec_title in sections:
        # Unforced reference orbit (single level curve through I.C.)
        ax.contour(
            HH,
            LL,
            VV,
            levels=[V0],
            colors=["lightgray"],
            linewidths=1.2,
            linestyles="--",
        )

        # Forced trajectory
        ax.plot(x_sim[:, 0], x_sim[:, 2], color=color, lw=0.8, alpha=0.85)

        # Start and end markers
        ax.scatter([H0], [L0], color="green", s=60, zorder=5, label="Start")
        ax.scatter(
            [x_sim[-1, 0]], [x_sim[-1, 2]], color="red", s=60, zorder=5, label="End"
        )

        # Non-trivial equilibrium E*
        ax.scatter(
            [H_e],
            [L_e],
            color="black",
            marker="+",
            s=120,
            zorder=6,
            linewidths=1.5,
            label=f"$E^*$ ({H_e:.1f}, {L_e:.1f})",
        )

        # Nullclines (unforced):
        #   dH/dt=0  →  L = a1/a2  (horizontal)  or  H = 0
        #   dL/dt=0  →  H = b1/b2  (vertical)    or  L = 0
        ax.axhline(
            L_e,
            color="steelblue",
            lw=0.7,
            ls=":",
            alpha=0.5,
            label=r"$\dot{H}=0$ nullcline",
        )
        ax.axvline(
            H_e,
            color="darkorange",
            lw=0.7,
            ls=":",
            alpha=0.5,
            label=r"$\dot{L}=0$ nullcline",
        )

        ax.set_xlabel(r"$H$ (prey, thousands)", fontsize=11)
        ax.set_ylabel(r"$L$ (predator, thousands)", fontsize=11)
        ax.set_title(sec_title, fontsize=11)
        ax.set_xlim(0, None)
        ax.set_ylim(0, None)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="upper right")

    plt.tight_layout()
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=150, bbox_inches="tight")


def plot_true_states(
    save_fig_as_id: str = None,
    save_fig_as_prog: str = None,
    save_fig_as_phase: str = None,
    save_fig_as_deriv: str = None,
):
    """
    Plot ground-truth signals for both sections, phase portrait, and
    a derivative accuracy comparison (true vs SG) for the ID section.
    """
    _plot_section(
        x_id,
        f_x_id,
        f_y_id,
        eta_H_id,
        eta_L_id,
        title="Section 1: Identification (OU + seasonal forcing)",
        color="steelblue",
        save_fig_as=save_fig_as_id,
    )
    _plot_section(
        x_prog,
        f_x_prog,
        f_y_prog,
        eta_H_prog,
        eta_L_prog,
        title="Section 2: Prognosis (ramped sinusoidal forcing — OOD)",
        color="darkorange",
        save_fig_as=save_fig_as_prog,
    )
    _plot_phase_portrait(save_fig_as=save_fig_as_phase)
    _plot_derivative_comparison(save_fig_as=save_fig_as_deriv)
    plt.show()


# ==============================================================================
# CLI entry point
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lotka-Volterra predator-prey data generator"
    )
    parser.add_argument(
        "--plot-id",
        default="",
        help="Filename to save identification time-series plot (blank = don't save)",
    )
    parser.add_argument(
        "--plot-prog",
        default="",
        help="Filename to save prognosis time-series plot (blank = don't save)",
    )
    parser.add_argument(
        "--plot-phase",
        default="",
        help="Filename to save phase portrait plot (blank = don't save)",
    )
    parser.add_argument(
        "--plot-deriv",
        default="",
        help="Filename to save derivative comparison plot (blank = don't save)",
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
        save_fig_as_phase=args.plot_phase or None,
        save_fig_as_deriv=args.plot_deriv or None,
    )

    if args.csv:
        save_csv(args.csv)
