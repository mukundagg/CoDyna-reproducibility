"""
FitzHugh-Nagumo ODE simulation data generator.

------------------------------------------------------------------------
SYSTEM (strong form)
------------------------------------------------------------------------

    dv/dt = v - v^3/3 - w + I_ext         ... (1)  fast (membrane potential)
    dw/dt = (1/tau) * (v + a - b*w)        ... (2)  slow (recovery variable)

Parameters (standard oscillatory regime):
    a = 0.7,   b = 0.8,   tau = 12.5

v  : membrane potential. Fast variable. Spikes sharply (+2 to -2) in O(1)
     time units. Driven by cubic nonlinearity v - v^3/3 (N-shaped nullcline).

w  : recovery variable. Slow variable. Evolves on timescale ~tau = 12.5.
     Provides negative feedback: as v rises, w slowly rises and pulls v back.
     This slow-fast coupling produces the spike-and-recovery oscillation.

I_ext : external current. Constant bias that shifts the v-nullcline.
     Below threshold (~0.34): stable fixed point, no oscillation.
     Above threshold: Hopf bifurcation -> stable limit cycle -> periodic spikes.

Timescale separation: tau = 12.5 means w evolves 12.5x slower than v.
This stiffness is the core challenge: single GP prior lambda must cover
both the fast spike (O(0.1) width) and slow recovery (O(10) width).

------------------------------------------------------------------------
CODYNA RECAST
------------------------------------------------------------------------

Both equations are known in structure. The UNKNOWN is eta — the full RHS
of the fast equation — because it mixes a nonlinear cubic in v with the
slow state w that is only partially observed.

    dv/dt = (v - w + I_ext) - eta,    eta := v^3/3    ... (3)  [IDENTIFY THIS]
    dw/dt = (1/tau)(v + a - b*w)                       ... (4)  [KNOWN, linear]

Split rationale:
    Known part of eq 1: (v - w + I_ext) — linear in state + known input
    Unknown part:        v^3/3           — cubic nonlinearity, cannot be
                                           expressed as linear function of state

    eq 2 is fully linear in (v, w) with known coefficients -> no latent needed.

State at each t_n: [v, v_dot, w, w_dot]
Measurements: noisy v only (w is not directly observed)
Target: recover eta = v^3/3 from noisy v(t)

Why eta is non-trivial despite simple form:
    v^3/3 is smooth and always positive (eta >= 0).
    During spike: v peaks ~+2  -> eta ~ 2.67
    At rest:      v ~ -1.2    -> eta ~ 0.58
    The range (0.58 to 2.67) must be resolved from v measurements
    contaminated by noise AND with w unobserved (w affects v trajectory
    but is not measured — smoother must infer w implicitly).

------------------------------------------------------------------------
OSCILLATION THRESHOLD

------------------------------------------------------------------------
OSCILLATION THRESHOLD
------------------------------------------------------------------------

FHN has a Hopf bifurcation as I_ext increases. For a=0.7, b=0.8, tau=12.5
the fixed point v* satisfies:  v* - v*^3/3 + (a/b) + I_ext*(1 - 1/b) = 0
(after eliminating w* = (v*+a)/b).

Approximate threshold: I_ext > ~0.34 (numerical). Above this the fixed point
loses stability and a stable limit cycle emerges.

I_ext_id = 0.5: well into oscillatory regime, ~4-5 spikes in T=100.
I_ext_prog_2 = 0.9: faster oscillation, higher amplitude, different period.

------------------------------------------------------------------------
NUMERICAL SCHEME: RK4 WITH SUB-STEPPING
------------------------------------------------------------------------

Each output interval [t_n, t_{n+1}] is split into n_substeps=10 RK4 steps.
dt_out = 0.1, dt_sub = 0.01.

RK4 update:
    k1 = f(y_n)
    k2 = f(y_n + 0.5*h*k1)
    k3 = f(y_n + 0.5*h*k2)
    k4 = f(y_n + h*k3)
    y_{n+1} = y_n + h*(k1 + 2k2 + 2k3 + k4)/6

RK4 is 4th-order accurate (local error O(h^5)). With h=0.01 and max
derivative ~3 (spike phase), global error per unit time ~ O(h^4) * 3 ~ 3e-8.
This is well below the 1% measurement noise added to v.

------------------------------------------------------------------------
IDENTIFICATION vs PROGNOSIS — KEY DIFFERENCES
------------------------------------------------------------------------

IDENTIFICATION:
    System: dv/dt = (v - w + 0.5) - eta,   eta = v^3/3   (I_ext = 0.5, constant)
    IC:     v0 = 0.5, w0 = 0.0
    Goal:   Learn eta(t) = v^3/3 from noisy v alone.
    Result: ~10 full spike-recovery cycles. eta always >= 0, peaks ~2.67 at spike.

PROGNOSIS:
    System: dv/dt = (v - w + I_ext(t)) - eta,   eta = v^3/3
            I_ext(t) = 0.5  for t < 100   (same as ID — model can anchor)
                     = 0.9  for t >= 100  (UNSEEN step change)
    IC:     v0 = -0.5, w0 = 0.3  (different phase on attractor basin)

    Key differences from ID:
    1. Different IC  -> transient before settling to limit cycle
    2. I_ext step at t=100:
         - v-nullcline shifts up -> limit cycle expands
         - Spikes more frequent (shorter period), higher amplitude
         - eta = v^3/3 peaks higher (~3.0+) because v spikes larger
    3. The nonlinear term v^3/3 (eta) is structurally unchanged —
       only the operating point shifts. Tests structural generalization.

I_ext stored as prog_I_ext — used in notebook to reconstruct full dv/dt.

------------------------------------------------------------------------
DATASET STRUCTURE
------------------------------------------------------------------------

N_t = 2001, T_FINAL = 200.0 => 2001 rows (ODE, no spatial dimension).

Columns:
  t_idx         -- integer time index
  t             -- physical time
  id_v          -- clean v(t)
  id_v_dot      -- dv/dt = v - v^3/3 - w + I_ext  (full time derivative)
  id_w          -- clean w(t)
  id_w_dot      -- (v + a - b*w)/tau  (= dw/dt)
  id_eta        -- v^3/3  (latent force: cubic nonlinearity only)
  id_v_meas     -- v + N(0, sigma^2), sigma = 0.01 * rms(v)
  id_I_ext      -- I_ext value (constant 0.5)
  prog_v        -- v(t) under stepped I_ext
  prog_v_dot    -- dv/dt = eta_prog
  prog_w        -- w(t)
  prog_w_dot    -- dw/dt
  prog_eta      -- latent force v - v^3/3 - w + I_ext(t)
  prog_I_ext    -- I_ext(t): 0.5 for t<50, 0.9 for t>=50
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np


SEED = 42
np.random.seed(SEED)

# Time grid
T_FINAL = 200.0
N_t = 2001
t_vec = np.linspace(0.0, T_FINAL, N_t)
dt = float(t_vec[1] - t_vec[0])   # 0.1

# FHN parameters
A_FHN = 0.7    # recovery offset
B_FHN = 0.8    # recovery damping
TAU   = 12.5   # timescale ratio (slow w / fast v)

I_EXT_ID     = 0.5   # identification: constant drive throughout
I_EXT_PROG_1 = 0.5   # prognosis: drive for t < 100 (same as ID — model can anchor)
I_EXT_PROG_2 = 0.2   # prognosis: drive for t >= 100 — below Hopf threshold (~0.34), quiescence
T_STEP       = 100.0  # time of I_ext step change in prognosis


def _fhn_rhs(v, w, I_ext):
    dv = v - v**3 / 3.0 - w + I_ext
    dw = (v + A_FHN - B_FHN * w) / TAU
    return dv, dw


def _simulate_fhn(v0, w0, I_ext_fn, n_substeps=10):
    """RK4 integration. I_ext_fn(t) -> float."""
    v = float(v0)
    w = float(w0)
    dt_sub = dt / n_substeps

    v_out = np.zeros(N_t)
    w_out = np.zeros(N_t)
    v_out[0] = v
    w_out[0] = w

    for n in range(N_t - 1):
        t_n = t_vec[n]
        for _ in range(n_substeps):
            I = float(I_ext_fn(t_n))
            dv1, dw1 = _fhn_rhs(v, w, I)
            dv2, dw2 = _fhn_rhs(v + 0.5 * dt_sub * dv1, w + 0.5 * dt_sub * dw1, I)
            dv3, dw3 = _fhn_rhs(v + 0.5 * dt_sub * dv2, w + 0.5 * dt_sub * dw2, I)
            dv4, dw4 = _fhn_rhs(v + dt_sub * dv3,       w + dt_sub * dw3,       I)
            v += dt_sub * (dv1 + 2 * dv2 + 2 * dv3 + dv4) / 6.0
            w += dt_sub * (dw1 + 2 * dw2 + 2 * dw3 + dw4) / 6.0
            t_n += dt_sub
        v_out[n + 1] = v
        w_out[n + 1] = w

    return v_out, w_out


# --- Identification ---
v_id, w_id = _simulate_fhn(0.5, 0.0, lambda t: I_EXT_ID)
I_ext_id_vec = np.full(N_t, I_EXT_ID)
# CoDyna recast: dv/dt = (v - w + I_ext) - eta,   eta := v^3/3
# eta is the cubic nonlinearity — the only structurally unknown term.
# (v - w + I_ext) is the known linear/affine part of the dynamics.
eta_id   = v_id**3 / 3.0                                        # latent: cubic only
v_dot_id = v_id - eta_id - w_id + I_ext_id_vec                  # dv/dt = v - v^3/3 - w + I_ext
w_dot_id = (v_id + A_FHN - B_FHN * w_id) / TAU                 # known, linear

noise_std  = 0.01 * float(np.sqrt(np.mean(v_id**2)))
id_v_meas  = v_id + noise_std * np.random.randn(N_t)

# --- Prognosis (I_ext step 0.5 -> 0.9 at T_STEP=100) ---
def _I_prog(t):
    return I_EXT_PROG_1 if t < T_STEP else I_EXT_PROG_2

v_prog, w_prog = _simulate_fhn(-0.5, 0.3, _I_prog)
I_ext_prog_vec = np.where(t_vec < T_STEP, I_EXT_PROG_1, I_EXT_PROG_2)
eta_prog   = v_prog**3 / 3.0                                     # latent: cubic only
v_dot_prog = v_prog - eta_prog - w_prog + I_ext_prog_vec         # dv/dt full RHS
w_dot_prog = (v_prog + A_FHN - B_FHN * w_prog) / TAU


def to_dataframe():
    import pandas as pd
    return pd.DataFrame(
        {
            "t_idx":      np.arange(N_t, dtype=int),
            "t":          t_vec,
            "id_v":       v_id,
            "id_v_dot":   v_dot_id,
            "id_w":       w_id,
            "id_w_dot":   w_dot_id,
            "id_eta":     eta_id,
            "id_v_meas":  id_v_meas,
            "id_I_ext":   I_ext_id_vec,
            "prog_v":     v_prog,
            "prog_v_dot": v_dot_prog,
            "prog_w":     w_prog,
            "prog_w_dot": w_dot_prog,
            "prog_eta":   eta_prog,
            "prog_I_ext": I_ext_prog_vec,
        }
    )


def save_csv(path="fitzhugh_nagumo_data.csv"):
    to_dataframe().to_csv(path, index=False)
    print(f"Saved {path} ({N_t} rows)")


def _plot_id(path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"FitzHugh-Nagumo identification  [I_ext={I_EXT_ID}, T={T_FINAL}, "
        f"a={A_FHN}, b={B_FHN}, tau={TAU}, ~10 cycles]"
    )

    ax = axes[0, 0]
    ax.plot(t_vec, v_id, lw=1.2, label="v (clean)")
    ax.plot(t_vec, id_v_meas, alpha=0.35, lw=0.5, label="v_meas")
    ax.set_xlabel("t"); ax.set_ylabel("v")
    ax.set_title("v(t) membrane potential"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(t_vec, w_id, color="C1", lw=1.2)
    ax.set_xlabel("t"); ax.set_ylabel("w")
    ax.set_title("w(t) recovery variable")

    ax = axes[1, 0]
    ax.plot(t_vec, eta_id, color="C2", lw=1.0)
    ax.set_xlabel("t"); ax.set_ylabel(r"$\eta$")
    ax.set_title(r"$\eta = v^3/3$  (latent force, cubic nonlinearity)")

    ax = axes[1, 1]
    ax.plot(v_id, w_id, color="C3", lw=0.8)
    ax.set_xlabel("v"); ax.set_ylabel("w")
    ax.set_title("Phase portrait (limit cycle)")

    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _plot_prog(path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"FitzHugh-Nagumo prognosis  "
        f"[I_ext: {I_EXT_PROG_1} → {I_EXT_PROG_2} step at t={T_STEP:.0f}, T={T_FINAL}]"
    )

    ax = axes[0, 0]
    ax.plot(t_vec, v_prog, lw=1.2)
    ax.axvline(T_STEP, color="k", ls="--", lw=0.8, label=f"I_ext step")
    ax.set_xlabel("t"); ax.set_ylabel("v")
    ax.set_title("v(t)"); ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(t_vec, w_prog, color="C1", lw=1.2)
    ax.axvline(T_STEP, color="k", ls="--", lw=0.8)
    ax.set_xlabel("t"); ax.set_ylabel("w")
    ax.set_title("w(t) recovery variable")

    ax = axes[1, 0]
    ax.plot(t_vec, eta_prog, color="C2", lw=1.0)
    ax.axvline(T_STEP, color="k", ls="--", lw=0.8)
    ax.set_xlabel("t"); ax.set_ylabel(r"$\eta$")
    ax.set_title(r"$\eta = v^3/3$  (latent force, cubic nonlinearity)")

    ax = axes[1, 1]
    # colour-split phase portrait: pre/post step
    idx = np.searchsorted(t_vec, T_STEP)
    ax.plot(v_prog[:idx], w_prog[:idx], color="C0", lw=0.8, label=f"I={I_EXT_PROG_1}")
    ax.plot(v_prog[idx:], w_prog[idx:], color="C3", lw=0.8, label=f"I={I_EXT_PROG_2}")
    ax.set_xlabel("v"); ax.set_ylabel("w")
    ax.set_title("Phase portrait (two limit cycles)")
    ax.legend(fontsize=8)

    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_true_states(save_fig_as_id=None, save_fig_as_prog=None):
    _plot_id(save_fig_as_id)
    _plot_prog(save_fig_as_prog)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FitzHugh-Nagumo data generator")
    parser.add_argument("--csv", default="")
    parser.add_argument("--plot-id", default="")
    parser.add_argument("--plot-prog", default="")
    args = parser.parse_args()

    if args.csv:
        save_csv(args.csv)
    plot_true_states(
        save_fig_as_id=args.plot_id or None,
        save_fig_as_prog=args.plot_prog or None,
    )
