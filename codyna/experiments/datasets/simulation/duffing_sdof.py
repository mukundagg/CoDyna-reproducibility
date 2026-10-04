"""
Duffing SDOF — Simulation Data Generator
=========================================
Produces two independent simulation datasets for the Duffing oscillator:

    m*q'' + c*q' + k*q + alpha*q^3 = f(t)

System parameters (shared):
    mass      = 1.0
    damping   = 0.2
    stiffness = 100.0
    alpha     = 1000.0  (cubic nonlinearity coefficient)

State vector at each time step: x = [q, v, a]
Latent nonlinear force:         eta = alpha * q^3

Both sections are simulated from rest on a longer internal horizon, then an
initial warmup segment is discarded before export. Identification uses a 5 s
warmup; prognosis uses a 10 s warmup. The exported dataset therefore begins in
an already active regime while preserving the original physical dynamics.

Section 1 — Identification
    Forcing: white noise low-pass filtered via a 5th-order Butterworth filter (cutoff 10 Hz).
    Used for GP-SDE smoother training + Heteroskedastic Bayesian Sparse Regression (HBSR) mapper fitting.
    Measurements: noisy acceleration + clean external force.

Section 2 — Prognosis
    Forcing: sinusoidal chirp (0.5 -> 3 Hz, ramped amplitude).
    Entirely unseen during training — used for out-of-distribution evaluation.
    No measurement noise added (ground-truth prognosis evaluation).
"""

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

# ==============================================================================
# Shared configuration
# ==============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Time grid
dt = 5e-3
T_record = 20.0
N_record = int(T_record / dt)
t_vec = np.arange(N_record) * dt

id_warmup_steps = 1000
id_N_sim = N_record + id_warmup_steps
id_T_sim = id_N_sim * dt
id_t_sim = np.arange(id_N_sim) * dt

prog_warmup_steps = 2000
prog_N_sim = N_record + prog_warmup_steps
prog_T_sim = prog_N_sim * dt
prog_t_sim = np.arange(prog_N_sim) * dt

# System parameters
mass = 1.0
damping = 0.2
stiffness = 100.0
alpha = 1000.0


def _white_noise_butter(N: int, dt: float, sigma: float) -> np.ndarray:
    """Bandlimited white noise: Gaussian noise low-pass filtered at 10 Hz."""
    fs = 1.0 / dt
    raw = sigma * np.random.randn(N)
    b, a = butter(5, 10.0 / (fs / 2.0), btype="low")
    return filtfilt(b, a, raw)


def _rk4_simulate(f_interp: interp1d, time_grid: np.ndarray) -> np.ndarray:
    """
    Simulate the Duffing oscillator under forcing f(t) using RK4.

    Returns x of shape (len(time_grid), 3): columns are [q, v, a].
    Acceleration at each step is computed consistently from the EOM
    at (t_{k+1}, q_{k+1}, v_{k+1}) rather than from finite differences.
    """

    def eom(t: float, qv: np.ndarray) -> np.ndarray:
        q, v = qv
        f_t = float(f_interp(t))
        a = (f_t - damping * v - stiffness * q - alpha * q**3) / mass
        return np.array([v, a], dtype=float)

    n_steps = len(time_grid)
    x = np.zeros((n_steps, 3), dtype=float)  # columns: [q, v, a]

    for k in range(n_steps - 1):
        tk = time_grid[k]
        xk = x[k, :2]  # [q, v]

        k1 = eom(tk, xk)
        k2 = eom(tk + dt / 2.0, xk + (dt / 2.0) * k1)
        k3 = eom(tk + dt / 2.0, xk + (dt / 2.0) * k2)
        k4 = eom(tk + dt, xk + dt * k3)

        x_next = xk + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        qn, vn = x_next

        # Acceleration evaluated at the arrived state for EOM consistency
        f_next = float(f_interp(time_grid[k + 1]))
        a_next = (f_next - damping * vn - stiffness * qn - alpha * qn**3) / mass

        x[k + 1, 0] = qn
        x[k + 1, 1] = vn
        x[k + 1, 2] = a_next

    return x


# ==============================================================================
# Section 1 — Identification dataset
#   Forcing: white noise low-pass filtered via 5th-order Butterworth (cutoff 10 Hz)
#   Measurements: noisy acceleration + clean external force
# ==============================================================================

# External forcing
f_id_full = _white_noise_butter(id_N_sim, dt, sigma=10.0)
f_id_interp = interp1d(
    id_t_sim,
    f_id_full,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)

# Ground-truth state trajectory:  x_id[:, 0]=q,  x_id[:, 1]=v,  x_id[:, 2]=a
x_id_full = _rk4_simulate(f_id_interp, id_t_sim)

# Latent nonlinear restoring force
eta_id_full = alpha * x_id_full[:, 0] ** 3

# Measurements
#   Acceleration: 5% Gaussian noise relative to true RMS
#   External force: clean (measurement noise negligible)
accel_noise_std = 0.05 * np.std(x_id_full[:, 2])
accel_meas_id_full = x_id_full[:, 2] + np.random.randn(id_N_sim) * accel_noise_std
force_meas_id_full = f_id_full

id_record_slice = slice(id_warmup_steps, None)

x_id = x_id_full[id_record_slice]
eta_id = eta_id_full[id_record_slice]
accel_meas_id = accel_meas_id_full[id_record_slice]
force_meas_id = force_meas_id_full[id_record_slice]
f_id = f_id_full[id_record_slice]

# Stacked observation array: (N_record, 2) — [a_meas, f_meas]
y_id = np.column_stack([accel_meas_id, force_meas_id])


# ==============================================================================
# Section 2 — Prognosis dataset
#   Forcing: sinusoidal chirp (0.5 -> 3 Hz, linearly ramped amplitude)
#   Simulated on the full horizon, then recorded after a 10 s warmup
#   No measurement noise — used as clean ground truth for evaluation
# ==============================================================================

# Chirp forcing: frequency sweeps linearly from f0 to f1 Hz over duration prog_T_sim
f0_chirp, f1_chirp = 0.5, 3.0
A_chirp = 8.0
phase_chirp = (
    2.0
    * np.pi
    * (f0_chirp * prog_t_sim + 0.5 * (f1_chirp - f0_chirp) * prog_t_sim**2 / prog_T_sim)
)
env_chirp = A_chirp * (0.5 + 0.5 * prog_t_sim / prog_T_sim)
f_prog_full = env_chirp * np.sin(phase_chirp)

f_prog_interp = interp1d(
    prog_t_sim,
    f_prog_full,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)

# Ground-truth state trajectory:  x_prog[:, 0]=q,  x_prog[:, 1]=v,  x_prog[:, 2]=a
x_prog_full = _rk4_simulate(f_prog_interp, prog_t_sim)

# Latent nonlinear restoring force
eta_prog_full = alpha * x_prog_full[:, 0] ** 3

prog_record_slice = slice(prog_warmup_steps, None)

x_prog = x_prog_full[prog_record_slice]
eta_prog = eta_prog_full[prog_record_slice]
f_prog = f_prog_full[prog_record_slice]


# ==============================================================================
# CSV database export
# ==============================================================================


def to_dataframe():
    """
    Returns a single wide-format DataFrame with all simulation data.

    Columns:
        t                — shared time vector (s)

        id_q             — true displacement   (identification)
        id_v             — true velocity        (identification)
        id_a             — true acceleration    (identification)
        id_eta           — true latent force eta = alpha*q^3  (identification)
        id_f             — external forcing (Butterworth-filtered white noise)
        id_accel_meas    — noisy acceleration measurement (5% Gaussian noise)

        prog_q           — true displacement   (prognosis)
        prog_v           — true velocity        (prognosis)
        prog_a           — true acceleration    (prognosis)
        prog_eta         — true latent force eta = alpha*q^3  (prognosis)
        prog_f           — external forcing (chirp)
    """
    import pandas as pd

    return pd.DataFrame(
        {
            "t": t_vec,
            "id_q": x_id[:, 0],
            "id_v": x_id[:, 1],
            "id_a": x_id[:, 2],
            "id_eta": eta_id,
            "id_f": f_id,
            "id_accel_meas": accel_meas_id,
            "prog_q": x_prog[:, 0],
            "prog_v": x_prog[:, 1],
            "prog_a": x_prog[:, 2],
            "prog_eta": eta_prog,
            "prog_f": f_prog,
        }
    )


def save_csv(path: str = "duffing_sdof.csv"):
    """Save the simulation database to a CSV file."""
    to_dataframe().to_csv(path, index=False)
    print(f"Saved {path}  ({N_record} rows x 12 columns)")


# ==============================================================================
# Visualization — True states for both sections
# ==============================================================================


def _plot_section(signals, title, color, save_fig_as=None):
    """Plot one simulation section in its own figure window."""
    labels = [
        r"$q$ (displacement)",
        r"$v$ (velocity)",
        r"$a$ (acceleration)",
        r"$\eta = \alpha q^3$",
        r"$f(t)$ (forcing)",
    ]
    fig, axes = plt.subplots(len(labels), 1, figsize=(12, 3 * len(labels)), sharex=True)
    fig.suptitle(title, fontsize=14, y=0.975)
    for ax, label, y in zip(axes, labels, signals):
        ax.plot(t_vec, y, color=color, lw=0.8)
        ax.set_ylabel(label, fontsize=12, labelpad=0)
        ax.yaxis.set_label_coords(-0.035, 0.5)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)", fontsize=12)
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=150, bbox_inches="tight")


def plot_true_states(save_fig_as_id: str = None, save_fig_as_prog: str = None):
    """
    Plot ground-truth states [q, v, a, eta, f] for both simulation sections,
    each in a separate figure window.
    """
    _plot_section(
        signals=[x_id[:, 0], x_id[:, 1], x_id[:, 2], eta_id, f_id],
        title="Section 1: Identification (Broadband noise)",
        color="steelblue",
        save_fig_as=save_fig_as_id,
    )
    _plot_section(
        signals=[x_prog[:, 0], x_prog[:, 1], x_prog[:, 2], eta_prog, f_prog],
        title="Section 2: Prognosis  (Chirp forcing)",
        color="darkorange",
        save_fig_as=save_fig_as_prog,
    )
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Duffing SDOF data generator")
    parser.add_argument(
        "--plot-id",
        default="",
        help="Filename to save identification plot (blank = don't save)",
    )
    parser.add_argument(
        "--plot-prog",
        default="",
        help="Filename to save prognosis plot (blank = don't save)",
    )
    parser.add_argument(
        "--csv", default="", help="Path to save CSV dataset (blank = don't save)"
    )
    args = parser.parse_args()

    plot_true_states(
        save_fig_as_id=args.plot_id or None,
        save_fig_as_prog=args.plot_prog or None,
    )

    if args.csv:
        save_csv(args.csv)
