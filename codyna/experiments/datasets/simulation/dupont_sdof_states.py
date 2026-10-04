"""
Dupont-style SDOF implicit Coulomb-friction simulator
=====================================================

Two-section simulation (identification + prognosis) matching the Duffing SDOF structure.

Model:
    m*qddot + B*qdot + mu*abs(C*qddot + D)*s = tau(t)

    Latent force:  eta = B*qdot  (viscous damping — unknown to CoDyna)
    Implicit part: mu*abs(C*qddot + D)*s — Coulomb normal force depends on qddot

    LFM failure: LFM writes m*qddot = f(q, qdot) + GP(t), assuming explicit structure.
    The Coulomb term makes the EOM implicit in qddot even after subtracting eta.
    LFM prognosis is off by O(mu*|C*qddot+D|) due to missing implicit friction.

    Fn = C*qddot + D
    s  = sign(qdot) for sliding;  s=0 (sticking) when |qdot|<eps_v and |tau-B*qdot|<=mu*|D|

Parameters satisfy mu < A/C (Painleve-free: unique implicit solution always exists).

Section 1 — Identification
    Forcing: broadband white noise filtered via 5th-order Butterworth (cutoff 2 Hz)
    Measurements: noisy qddot + noisy tau

Section 2 — Prognosis
    Forcing: sinusoidal chirp (0.5->3 Hz, linearly ramped amplitude)
    No measurement noise — clean ground truth for out-of-distribution evaluation
"""

import argparse
import random
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import interp1d
from scipy.signal import butter, filtfilt

# ==============================================================================
# Reproducibility and shared time grid
# ==============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

dt = 5e-3
T_record = 20.0
N_record = int(T_record / dt)
t_vec = np.arange(N_record) * dt

id_warmup_steps = 1000
id_N_sim = N_record + id_warmup_steps
id_t_sim = np.arange(id_N_sim) * dt

prog_warmup_steps = 2000
prog_N_sim = N_record + prog_warmup_steps
prog_t_sim = np.arange(prog_N_sim) * dt
prog_T_sim = prog_N_sim * dt


# ==============================================================================
# Dupont scalar law parameters
# ==============================================================================


@dataclass
class DupontParams:
    # m*a + B*v + mu*abs(C*a + D)*s = tau
    # eta = B*v  (latent force — viscous damping with unknown coefficient B)
    A: float = 1.0  # effective mass
    B: float = 2.0  # damping coefficient — this defines the latent force eta = B*qdot
    C: float = 0.3  # contact geometry coupling coefficient
    D: float = 2.0  # contact geometry offset
    mu: float = (
        0.5  # mu < A/C=3.33: Painleve-free, unique implicit solution always exists
    )


params = DupontParams()

# Painleve check
_critical_mu = params.A / params.C
_margin = _critical_mu - params.mu
if _margin > 0:
    print(
        f"[Dupont] Painleve-FREE: mu={params.mu} < A/C={_critical_mu:.4f}"
        f"  (margin={_margin:.4f})"
    )
else:
    print(
        f"[Dupont] WARNING — Painleve ACTIVE: mu={params.mu} >= A/C={_critical_mu:.4f}"
        f"  (margin={_margin:.4f})  Simulation may be physically invalid at branch failures."
    )


# ==============================================================================
# Forcing generators
# ==============================================================================


def white_noise_butter(
    N: int, dt: float, sigma: float, cutoff_hz: float = 10.0
) -> np.ndarray:
    fs = 1.0 / dt
    raw = sigma * np.random.randn(N)
    b, a = butter(5, cutoff_hz / (fs / 2.0), btype="low")
    return filtfilt(b, a, raw)


def chirp_forcing(
    t_grid: np.ndarray,
    T_total: float,
    f0_hz: float = 0.5,
    f1_hz: float = 3.0,
    amplitude: float = 5.0,
) -> np.ndarray:
    """Sinusoidal chirp sweeping linearly from f0 to f1 Hz with ramped amplitude."""
    phase = 2.0 * np.pi * (f0_hz * t_grid + 0.5 * (f1_hz - f0_hz) * t_grid**2 / T_total)
    envelope = amplitude * (0.5 + 0.5 * t_grid / T_total)
    return envelope * np.sin(phase)


# Identification forcing: broadband noise
tau_id_full = white_noise_butter(id_N_sim, dt, sigma=300.0, cutoff_hz=2.0)
tau_id_interp = interp1d(
    id_t_sim,
    tau_id_full,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)

# Prognosis forcing: chirp
tau_prog_full = chirp_forcing(
    prog_t_sim, prog_T_sim, f0_hz=0.5, f1_hz=3.0, amplitude=60.0
)
tau_prog_interp = interp1d(
    prog_t_sim,
    tau_prog_full,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)


# ==============================================================================
# Implicit acceleration solve (with sticking)
# ==============================================================================


def _sliding_candidates(v: float, tau: float, p: DupontParams, s: float) -> list[float]:
    """Closed-form accelerations for sliding branch s=+1 or s=-1.

    EOM: A*a + B*v + mu*|C*a + D|*s = tau
    r = tau - B*v  (residual after subtracting viscous damping)
    Two linear sub-problems depending on sign of (C*a + D).
    """
    r = tau - p.B * v
    out = []

    # Branch: C*a + D >= 0  →  |C*a+D| = C*a+D
    denom_pos = p.A + p.mu * p.C * s
    if abs(denom_pos) > 1e-12:
        a_pos = (r - p.mu * p.D * s) / denom_pos
        if p.C * a_pos + p.D >= -1e-10:
            out.append(float(a_pos))

    # Branch: C*a + D <= 0  →  |C*a+D| = -(C*a+D)
    denom_neg = p.A - p.mu * p.C * s
    if abs(denom_neg) > 1e-12:
        a_neg = (r + p.mu * p.D * s) / denom_neg
        if p.C * a_neg + p.D <= 1e-10:
            out.append(float(a_neg))

    uniq: list[float] = []
    for a in out:
        if not any(abs(a - b) < 1e-8 for b in uniq):
            uniq.append(a)
    return uniq


def solve_acceleration(
    q: float,
    v: float,
    tau: float,
    p: DupontParams,
    previous_a: float,
    previous_s: float,
) -> tuple[float, float, int, bool]:
    """
    Returns (acceleration, friction_sign, n_roots, branch_switched).

    Sticking (s=0): checked first when |v|<eps_v and net force within static capacity.
    Sliding (s=±1): implicit 2-branch solve; picks candidate closest to previous_a.
    Branch switch: only fires if unique solution not found — signals Painleve territory.
    """
    eps_v = 1e-7

    # Sticking check: net residual force after damping vs. static friction capacity
    net_force = tau - p.B * v
    static_capacity = p.mu * abs(p.D)
    if abs(v) < eps_v and abs(net_force) <= static_capacity:
        return 0.0, 0.0, 1, False

    # Determine sliding direction
    if v > eps_v:
        s0 = 1.0
    elif v < -eps_v:
        s0 = -1.0
    else:
        s0 = previous_s if previous_s != 0.0 else (1.0 if net_force >= 0.0 else -1.0)

    cand = _sliding_candidates(v, tau, p, s0)
    switched = False

    if not cand:
        # Painleve branch failure — only reachable when mu >= A/C
        s0 = -s0
        cand = _sliding_candidates(v, tau, p, s0)
        switched = True

    if not cand:
        # Last resort: kink projection Fn=0
        return float(-p.D / p.C), s0, 0, switched

    a = min(cand, key=lambda z: abs(z - previous_a))
    return float(a), s0, len(cand), switched


# ==============================================================================
# RK4 simulation
# ==============================================================================


def simulate(
    time_grid: np.ndarray,
    tau_fn: interp1d,
    p: DupontParams,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """RK4 integrate the Dupont SDOF. Returns (x, eta, Fn, root_count, branch_s, switched).

    eta = B*v (viscous damping force — the latent variable identified by CoDyna)
    """
    n = len(time_grid)
    x = np.zeros((n, 3), dtype=float)  # [q, qdot, qddot]
    eta = np.zeros(n, dtype=float)
    Fn = np.zeros(n, dtype=float)
    root_count = np.zeros(n, dtype=int)
    branch_s = np.ones(n, dtype=float)
    switched_arr = np.zeros(n, dtype=bool)

    prev_a, prev_s = 0.0, 1.0

    def rhs(t: float, qv: np.ndarray, pa: float, ps: float):
        q, v = float(qv[0]), float(qv[1])
        tau_t = float(tau_fn(t))
        a, s, nr, sw = solve_acceleration(q, v, tau_t, p, pa, ps)
        deriv = np.array([0.0, 0.0]) if s == 0.0 else np.array([v, a], dtype=float)
        return deriv, a, s, nr, sw

    for k in range(n - 1):
        tk = time_grid[k]
        qv = x[k, :2]

        k1, a1, s1, _, _ = rhs(tk, qv, prev_a, prev_s)
        k2, a2, s2, _, _ = rhs(tk + dt / 2, qv + dt * k1 / 2, a1, s1)
        k3, a3, s3, _, _ = rhs(tk + dt / 2, qv + dt * k2 / 2, a2, s2)
        k4, a4, s4, _, _ = rhs(tk + dt, qv + dt * k3, a3, s3)

        qv_next = qv + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        x[k + 1, 0] = qv_next[0]
        x[k + 1, 1] = qv_next[1]

        tau_next = float(tau_fn(time_grid[k + 1]))
        a_next, s_next, nr_next, sw_next = solve_acceleration(
            x[k + 1, 0], x[k + 1, 1], tau_next, p, a4, s4
        )

        if s_next == 0.0:
            x[k + 1, 1] = 0.0

        x[k + 1, 2] = a_next
        # Latent force: viscous damping B*v (what CoDyna identifies)
        eta[k + 1] = p.B * x[k + 1, 1]
        Fn[k + 1] = p.C * a_next + p.D
        root_count[k + 1] = nr_next
        branch_s[k + 1] = s_next
        switched_arr[k + 1] = sw_next

        prev_a = a_next
        prev_s = s_next

    eta[0] = p.B * x[0, 1]
    Fn[0] = p.C * x[0, 2] + p.D
    root_count[0] = 1
    return x, eta, Fn, root_count, branch_s, switched_arr


# ==============================================================================
# Section 1 — Identification dataset
# ==============================================================================

x_id_full, eta_id_full, Fn_id_full, rc_id_full, bs_id_full, sw_id_full = simulate(
    id_t_sim, tau_id_interp, params
)

id_rec = slice(id_warmup_steps, None)
q = x_id_full[id_rec, 0]
qdot = x_id_full[id_rec, 1]
qddot = x_id_full[id_rec, 2]
eta = eta_id_full[id_rec]
Fn = Fn_id_full[id_rec]
tau = tau_id_full[id_rec]
root_count = rc_id_full[id_rec]
branch_s = bs_id_full[id_rec]
switched = sw_id_full[id_rec]

_sw_frac = switched.mean() * 100
if switched.any():
    print(
        f"[Dupont ID]  Branch failures (Painleve): {switched.sum()} steps ({_sw_frac:.2f}%)"
    )
else:
    print("[Dupont ID]  No branch failures — simulation physically consistent.")

print(
    f"[Dupont ID]  eta=B*v  range=[{eta.min():.2f}, {eta.max():.2f}]  rms={np.sqrt(np.mean(eta**2)):.2f}"
)
print(
    f"[Dupont ID]  tau      range=[{tau.min():.2f}, {tau.max():.2f}]  rms={np.sqrt(np.mean(tau**2)):.2f}"
)
print(
    f"[Dupont ID]  Coulomb  rms={np.sqrt(np.mean((params.mu * np.abs(Fn) * np.sign(qdot + 1e-20)) ** 2)):.2f}"
)

# Measurements
id_qddot_noise_std = 0.05 * np.std(qddot)

q_meas = q + np.random.randn(N_record) * (0.01 * np.std(q))
qdot_meas = qdot + np.random.randn(N_record) * (0.01 * np.std(qdot))
qddot_meas = qddot + np.random.randn(N_record) * id_qddot_noise_std
eta_meas = eta + np.random.randn(N_record) * (0.03 * max(np.std(eta), 1e-9))
tau_meas = tau.copy()


# ==============================================================================
# Section 2 — Prognosis dataset
# ==============================================================================

x_prog_full, eta_prog_full, Fn_prog_full, rc_prog_full, bs_prog_full, sw_prog_full = (
    simulate(prog_t_sim, tau_prog_interp, params)
)

prog_rec = slice(prog_warmup_steps, None)
q_prog = x_prog_full[prog_rec, 0]
qdot_prog = x_prog_full[prog_rec, 1]
qddot_prog = x_prog_full[prog_rec, 2]
eta_prog = eta_prog_full[prog_rec]
Fn_prog = Fn_prog_full[prog_rec]
tau_prog = tau_prog_full[prog_rec]
branch_s_prog = bs_prog_full[prog_rec]
switched_prog = sw_prog_full[prog_rec]

_sw_prog_frac = switched_prog.mean() * 100
if switched_prog.any():
    print(
        f"[Dupont Prog] Branch failures (Painleve): {switched_prog.sum()} steps ({_sw_prog_frac:.2f}%)"
    )
else:
    print("[Dupont Prog] No branch failures — simulation physically consistent.")

prog_qddot_noise_std = 0.05 * np.std(qddot_prog)

q_prog_meas = q_prog + np.random.randn(N_record) * (0.01 * np.std(q_prog))
qdot_prog_meas = qdot_prog + np.random.randn(N_record) * (0.01 * np.std(qdot_prog))
qddot_prog_meas = qddot_prog + np.random.randn(N_record) * prog_qddot_noise_std
eta_prog_meas = eta_prog + np.random.randn(N_record) * (
    0.03 * max(np.std(eta_prog), 1e-9)
)
tau_prog_meas = tau_prog.copy()


# ==============================================================================
# DataFrame / CSV export
# ==============================================================================


def to_dataframe():
    """
    Single wide-format DataFrame with both sections.

    Columns:
        t                    — shared time vector (s)

        id_q / id_qdot / id_qddot / id_eta / id_tau
                             — identification true states + forcing
                             — id_eta = B*qdot (latent damping force)
        id_Fn / id_branch_s / id_root_count / id_branch_switched
                             — identification implicit-solve diagnostics
        id_q_meas / id_qdot_meas / id_qddot_meas / id_eta_meas / id_tau_meas
                             — identification noisy measurements (tau_meas = tau, noise-free)

        prog_q / prog_qdot / prog_qddot / prog_eta / prog_tau
                             — prognosis true states + chirp forcing
        prog_Fn / prog_branch_s / prog_branch_switched
                             — prognosis implicit-solve diagnostics
        prog_q_meas / prog_qdot_meas / prog_qddot_meas / prog_eta_meas / prog_tau_meas
                             — prognosis noisy measurements
    """
    import pandas as pd

    return pd.DataFrame(
        {
            "t": t_vec,
            # identification — true
            "id_q": q,
            "id_qdot": qdot,
            "id_qddot": qddot,
            "id_eta": eta,
            "id_tau": tau,
            "id_Fn": Fn,
            "id_branch_s": branch_s,
            "id_root_count": root_count,
            "id_branch_switched": switched.astype(int),
            # identification — measurements
            "id_q_meas": q_meas,
            "id_qdot_meas": qdot_meas,
            "id_qddot_meas": qddot_meas,
            "id_eta_meas": eta_meas,
            "id_tau_meas": tau_meas,
            # prognosis — true
            "prog_q": q_prog,
            "prog_qdot": qdot_prog,
            "prog_qddot": qddot_prog,
            "prog_eta": eta_prog,
            "prog_tau": tau_prog,
            "prog_Fn": Fn_prog,
            "prog_branch_s": branch_s_prog,
            "prog_branch_switched": switched_prog.astype(int),
            # prognosis — measurements
            "prog_q_meas": q_prog_meas,
            "prog_qdot_meas": qdot_prog_meas,
            "prog_qddot_meas": qddot_prog_meas,
            "prog_eta_meas": eta_prog_meas,
            "prog_tau_meas": tau_prog_meas,
        }
    )


def save_csv(path: str = "dupont_sdof.csv"):
    to_dataframe().to_csv(path, index=False)
    n_cols = len(to_dataframe().columns)
    print(f"Saved {path}  ({N_record} rows x {n_cols} columns)")


# ==============================================================================
# Plots
# ==============================================================================


def plot_states(save_path: str | None = None):
    labels = [
        r"$q$",
        r"$\dot q$",
        r"$\ddot q$",
        r"$\eta=B\dot q$ (latent damping force)",
        r"$\tau(t)$, band-limited broadband input",
        r"$F_n=C\ddot q+D$",
    ]
    signals = [q, qdot, qddot, eta, tau, Fn]

    fig, axes = plt.subplots(6, 1, figsize=(13, 14), sharex=True)
    fig.suptitle(
        "Dupont-style implicit Coulomb-friction SDOF: identification states",
        fontsize=15,
        y=0.995,
    )
    for ax, sig, lab in zip(axes, signals, labels):
        ax.plot(t_vec, sig, lw=0.9)
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=170, bbox_inches="tight")


def plot_prog_states(save_path: str | None = None):
    labels = [
        r"$q$",
        r"$\dot q$",
        r"$\ddot q$",
        r"$\eta=B\dot q$ (latent damping force)",
        r"$\tau(t)$, chirp (0.5$\to$3 Hz)",
        r"$F_n=C\ddot q+D$",
    ]
    signals = [q_prog, qdot_prog, qddot_prog, eta_prog, tau_prog, Fn_prog]

    fig, axes = plt.subplots(6, 1, figsize=(13, 14), sharex=True)
    fig.suptitle(
        "Dupont-style implicit Coulomb-friction SDOF: prognosis states",
        fontsize=15,
        y=0.995,
    )
    for ax, sig, lab in zip(axes, signals, labels):
        ax.plot(t_vec, sig, lw=0.9)
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=170, bbox_inches="tight")


def plot_curve_with_measurements(save_path: str | None = None):
    """Plot (qddot, tau - eta) against the Dupont implicit friction curves."""
    lo = np.percentile(qddot, 0.25) - 2.0
    hi = np.percentile(qddot, 99.75) + 2.0
    a_grid = np.linspace(lo, hi, 2000)

    # Coulomb branches (eta removed): A*a + mu*|C*a+D|*sign_v = tau_eff
    tau_pos = params.A * a_grid + params.mu * np.abs(params.C * a_grid + params.D)
    tau_neg = params.A * a_grid - params.mu * np.abs(params.C * a_grid + params.D)

    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(a_grid, tau_pos, lw=2.0, label=r"Dupont skeleton $\dot q>0$")
    ax.plot(a_grid, tau_neg, lw=2.0, label=r"Dupont skeleton $\dot q<0$")

    # Effective forcing after removing latent damping: should lie on curves
    tau_eff_meas = tau_meas - eta
    idx = np.linspace(0, N_record - 1, min(1600, N_record)).astype(int)
    pos = branch_s[idx] > 0
    neg = branch_s[idx] < 0
    stuck = branch_s[idx] == 0

    ax.scatter(
        qddot_meas[idx][pos], tau_eff_meas[idx][pos], s=10, alpha=0.35, label=r"$s=+1$"
    )
    ax.scatter(
        qddot_meas[idx][neg], tau_eff_meas[idx][neg], s=10, alpha=0.35, label=r"$s=-1$"
    )
    if stuck.any():
        ax.scatter(
            qddot_meas[idx][stuck],
            tau_eff_meas[idx][stuck],
            s=10,
            alpha=0.35,
            label=r"$s=0$ (stuck)",
        )

    ax.axvline(-params.D / params.C, ls="--", lw=1.4, label=r"$F_n=0$ kink")
    ax.set_xlabel(r"$\ddot q$")
    ax.set_ylabel(r"$\tau - \eta$ (effective forcing)")
    ax.set_title("Measurements around Dupont folded acceleration curves")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=170, bbox_inches="tight")


def plot_measurement_timeseries(save_path: str | None = None):
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
    fig.suptitle(
        "Clean states with noisy measurements (identification)", fontsize=15, y=0.995
    )
    pairs = [
        (q, q_meas, r"$q$"),
        (qdot, qdot_meas, r"$\dot q$"),
        (qddot, qddot_meas, r"$\ddot q$"),
        (tau, tau_meas, r"$\tau$"),
    ]
    stride = 8
    for ax, (clean, meas, lab) in zip(axes, pairs):
        ax.plot(t_vec, clean, lw=1.0, label="clean")
        ax.scatter(
            t_vec[::stride], meas[::stride], s=5, alpha=0.35, label="noisy meas."
        )
        ax.set_ylabel(lab)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=170, bbox_inches="tight")


def plot_all(prefix: str = "dupont_sdof"):
    plot_states(f"{prefix}_id_states.png")
    plot_prog_states(f"{prefix}_prog_states.png")
    plot_curve_with_measurements(f"{prefix}_curve.png")
    plot_measurement_timeseries(f"{prefix}_measurements.png")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dupont-style SDOF implicit friction simulator"
    )
    parser.add_argument("--plot", action="store_true", help="Show and save plots")
    parser.add_argument("--prefix", default="dupont_sdof", help="Plot filename prefix")
    parser.add_argument("--csv", default="", help="CSV path (both id + prog sections)")
    args = parser.parse_args()

    if args.csv:
        save_csv(args.csv)
    if args.plot:
        plot_all(args.prefix)
