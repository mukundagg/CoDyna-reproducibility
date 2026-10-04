"""
Inviscid Burgers PDE simulation data generator.

IDENTIFICATION PDE (strong form):
    u_t + u u_x = 0                          ... (1)

Rewritten for CoDyna latent-force framework:
    u_t = -eta,    eta := u u_x              ... (2)

State: [u, u_t, u_x] at each (x_i, t_n).
Target: identify eta = u u_x from noisy u measurements.

PROGNOSIS PDE (forced):
    u_t + u u_x = f(t)                       ... (3)

    f(t) = 1.2*sin(2*pi*t/T) + 0.6*cos(6*pi*t/T)   (multi-frequency body force)

Conservative form:
    u_t + d/dx[u^2/2] = f(t)

Update with source:
    u_i^{n+1} = u_i^n - (dt/dx)*(F_{i+1/2} - F_{i-1/2}) + dt*f(t_n)

Rewritten for CoDyna:
    u_t = -eta + f(t),    eta := u u_x

f(t) is a known external forcing applied uniformly in space.
eta = u u_x remains the nonlinear latent force to identify.
prog_u_t = -eta_prog + f(t) reflects the full PDE RHS.
prog_f = f(t) stored separately so CoDyna can subtract it.

------------------------------------------------------------------------
NUMERICAL SCHEME: Rusanov (Local Lax-Friedrichs) Finite Volume
------------------------------------------------------------------------

Conservative form of (1):
    u_t + d/dx [f(u)] = 0,   f(u) = u^2 / 2  (Burgers flux)

Divide domain [-1, 1) into N_x uniform cells of width dx = 2/N_x.
Cell centre i has value u_i. Interface i+1/2 lies between cells i, i+1.

Rusanov numerical flux at interface i+1/2:
    F_{i+1/2} = 0.5*(f(u_i) + f(u_{i+1})) - 0.5*a_{i+1/2}*(u_{i+1} - u_i)

    a_{i+1/2} = max(|u_i|, |u_{i+1}|)   (local max wave speed)

The dissipation term -0.5*a*(u_r - u) upwinds in the characteristic
direction and is entropy-satisfying (E-flux): shocks satisfy Rankine-
Hugoniot and rarefaction fans are resolved without entropy violations.

Conservative cell update:
    u_i^{n+1} = u_i^n - (dt/dx) * (F_{i+1/2} - F_{i-1/2})

CFL stability:
    dt <= CFL * dx / max_i(|u_i|),   CFL = 0.45 < 1

Adaptive sub-stepping: each output interval dt is split into sub-steps
that individually satisfy CFL.

------------------------------------------------------------------------
DERIVATIVE u_x: CENTERED FINITE DIFFERENCES
------------------------------------------------------------------------

Spectral differentiation (FFT * ik) diverges (Gibbs) at shocks.
Centered FD with periodic wrap avoids this:

    (u_x)_i = (u_{i+1} - u_{i-1}) / (2 dx)

At a Rusanov-smeared shock (~2 cells wide), this gives a spike of
magnitude ~Delta_u / (2 dx): large but finite. Physically this
approximates the distributional derivative u_x = Delta_u * delta(x-x_s).

------------------------------------------------------------------------
WHY MULTI-MODE INITIAL CONDITIONS
------------------------------------------------------------------------

Single/dual-mode IC (e.g. sin(pi x)) degenerates quickly to a
piecewise-constant N-wave: u -> +1 or -1 in large flat regions,
u_x -> 0 everywhere except at 1-2 isolated shocks. Result: eta = u u_x
is nearly zero across most of the domain — poor identification target.

Multi-mode IC injects energy at many wavenumbers simultaneously:
    u0 = sum_{k=1}^{K} A_k * sin(k pi x + phi_k)

Each mode steepens independently with t*_k = 1/|min_x (k pi A_k cos(...))|.
Multiple shocks form at different locations and speeds, then interact
(merge / pass through) throughout T_FINAL. Between mergers the smooth
regions carry non-trivial u_x from interacting waves -> eta != 0
across the domain, not just at isolated spike locations.

Shock formation times for each mode independently:
    t*_k ~ 1 / (k pi A_k)

Mode 1: t* ~ 1/(pi*1.0)   ~ 0.318
Mode 2: t* ~ 1/(2pi*0.8)  ~ 0.199
Mode 3: t* ~ 1/(3pi*0.6)  ~ 0.177
Mode 4: t* ~ 1/(4pi*0.4)  ~ 0.199
Mode 5: t* ~ 1/(5pi*0.3)  ~ 0.212
Mode 6: t* ~ 1/(6pi*0.2)  ~ 0.265

First shock: t* ~ 0.18. T_FINAL = 0.80 gives ~4.4x post-shock while
shocks are still actively interacting (not yet fully merged).

------------------------------------------------------------------------
RANKINE-HUGONIOT (shock speed)
------------------------------------------------------------------------

At a shock with states (u_L, u_R):
    s = [f(u_R) - f(u_L)] / (u_R - u_L) = (u_L + u_R) / 2

Multi-mode IC creates shocks with varying u_L, u_R -> different speeds
-> shocks overtake each other -> mergers -> ongoing dynamics throughout.

------------------------------------------------------------------------
RAREFACTION FANS
------------------------------------------------------------------------

Where u0'(x) > 0, characteristics fan out -> smooth rarefaction.
Multi-mode IC creates alternating shock/rarefaction regions across x,
keeping u_x and eta non-zero between shock lines.

------------------------------------------------------------------------
COLORMAP NOTE
------------------------------------------------------------------------

Shock spike |u_x| >> |u_x|_smooth saturates a full-range colormap.
Clip to 99th percentile of |field| so smooth inter-shock variation
(the identification target) is visible. Shock fronts appear at color
extreme; exact magnitude is preserved in the CSV.

------------------------------------------------------------------------
DATASET STRUCTURE
------------------------------------------------------------------------

N_x = 256, N_t = 201, T_FINAL = 0.80 => 77056 -> 51456 rows.

Columns:
  t_idx, x_idx  -- integer grid indices
  t, x          -- physical coordinates
  id_u          -- clean u(x,t)
  id_u_t        -- -u u_x  (PDE RHS)
  id_u_x        -- centered-FD spatial gradient
  id_eta        -- u u_x   (latent force)
  id_u_meas     -- u + N(0, sigma^2), sigma = 0.01 * rms(u)
  prog_u        -- clean u(x,t) under forced PDE u_t + u u_x = f(t)
  prog_u_t      -- -u u_x + f(t)  (full PDE RHS)
  prog_u_x      -- centered-FD spatial gradient
  prog_eta      -- u u_x  (nonlinear latent force, without f)
  prog_f        -- f(t) value broadcast over x (known external forcing)
"""

import argparse
import random

import matplotlib.pyplot as plt
import numpy as np


SEED = 42
random.seed(SEED)
np.random.seed(SEED)

N_x = 256
N_t = 201
T_FINAL = 0.80
DOMAIN_LENGTH = 2.0

t_vec = np.linspace(0.0, T_FINAL, N_t)
x_vec = np.linspace(-1.0, 1.0, N_x, endpoint=False)  # periodic: x=-1 == x=+1
dt = float(t_vec[1] - t_vec[0])
dx = float(x_vec[1] - x_vec[0])                       # dx = 2 / N_x


def _flux(u):
    # Burgers flux: f(u) = u^2 / 2
    return 0.5 * u**2


def _rusanov_step(u, local_dt):
    u_r = np.roll(u, -1)                                    # u_{i+1}
    a = np.maximum(np.abs(u), np.abs(u_r))                  # local max wave speed
    flux_half = 0.5 * (_flux(u) + _flux(u_r)) - 0.5 * a * (u_r - u)   # F_{i+1/2}
    return u - (local_dt / dx) * (flux_half - np.roll(flux_half, 1))    # F_{i-1/2} = roll(+1)


def _rusanov_flux_div(u):
    u_r = np.roll(u, -1, axis=0)
    a = np.maximum(np.abs(u), np.abs(u_r))
    flux_half = 0.5 * (_flux(u) + _flux(u_r)) - 0.5 * a * (u_r - u)
    return (flux_half - np.roll(flux_half, 1, axis=0)) / dx


def _simulate(u0, f_t=None):
    """
    Simulate Burgers with optional spatially-uniform source f(t).
    f_t: array of shape (N_t,) — f value at each output time step.
         If None, solves homogeneous u_t + u u_x = 0.
    """
    u = np.asarray(u0, dtype=np.float64).copy()
    out = np.zeros((N_x, N_t), dtype=np.float64)
    out[:, 0] = u

    for n in range(N_t - 1):
        remaining = dt
        f_n = float(f_t[n]) if f_t is not None else 0.0
        while remaining > 1e-15:
            max_speed = max(float(np.max(np.abs(u))), 1e-8)
            stable_dt = 0.45 * dx / max_speed              # CFL = 0.45
            local_dt = min(remaining, stable_dt)
            u = _rusanov_step(u, local_dt) + local_dt * f_n   # source term
            remaining -= local_dt
        out[:, n + 1] = u

    return out


def _central_dx(field):
    """
    Periodic centered FD: (u_{i+1} - u_{i-1}) / (2 dx).
    Avoids Gibbs at shocks. Gives large-but-finite spike at smeared fronts.
    """
    return (np.roll(field, -1, axis=0) - np.roll(field, 1, axis=0)) / (2.0 * dx)


def _tvd_dx(field):
    """
    Periodic minmod/TVD slope. This is a shock-stable diagnostic derivative,
    not the conservative operator used to evolve u.
    """
    du_left = (field - np.roll(field, 1, axis=0)) / dx
    du_right = (np.roll(field, -1, axis=0) - field) / dx
    same_sign = du_left * du_right > 0.0
    return np.where(same_sign, np.sign(du_left) * np.minimum(np.abs(du_left), np.abs(du_right)), 0.0)


def _smooth_periodic(field):
    return 0.25 * np.roll(field, 1, axis=0) + 0.5 * field + 0.25 * np.roll(field, -1, axis=0)


# --- Identification dataset ---
# 6-mode IC: amplitudes [1.0, 0.8, 0.6, 0.4, 0.3, 0.2] with phase offsets.
# Creates ~6 independent steepening waves -> many shocks at different
# locations and speeds -> ongoing interaction throughout T_FINAL=0.80.
# t*_min ~ 0.18 (mode 3), field active from t~0.18 to t=0.80.
u0_id = (
    1.0 * np.sin(1.0 * np.pi * x_vec) +
    0.8 * np.sin(2.0 * np.pi * x_vec + 0.4) +
    0.6 * np.sin(3.0 * np.pi * x_vec + 0.9) +
    0.4 * np.sin(4.0 * np.pi * x_vec + 1.5) +
    0.3 * np.sin(5.0 * np.pi * x_vec + 0.2) +
    0.2 * np.sin(6.0 * np.pi * x_vec + 1.1)
)
# Normalise to max |u0| = 1 so wave speeds are O(1)
u0_id /= float(np.max(np.abs(u0_id)))

u_id = _simulate(u0_id)
u_x_id = _central_dx(u_id)
eta_id = u_id * u_x_id        # latent force eta = u u_x
u_t_id = -eta_id               # PDE: u_t = -eta
u_x_tvd_id = _tvd_dx(u_id)
u_x_tvd_smooth_id = 0.75 * u_x_tvd_id + 0.25 * _smooth_periodic(u_x_tvd_id)
eta_flux_id = _rusanov_flux_div(u_id)
eta_tvd_id = u_id * u_x_tvd_smooth_id
u_t_flux_id = -eta_flux_id

noise_std = 0.01 * float(np.sqrt(np.mean(u_id**2)))    # 1% RMS noise
id_u_meas = u_id + noise_std * np.random.randn(*u_id.shape)

# --- Prognosis dataset ---
# Different 6-mode IC with higher-frequency emphasis -> earlier, denser shocks.
# Modes 2-7 with phase offsets different from ID -> different shock pattern.
# PDE: u_t + u u_x = f(t)  (forced Burgers, spatially uniform source)
# f(t) = 0.4*sin(2*pi*t/T) + 0.2*cos(6*pi*t/T) — multi-frequency, amplitude ~0.4
# This modulates shock speeds and creates a richer eta identification target.
u0_prog = (
    0.6 * np.sin(2.0 * np.pi * x_vec + 0.7) +
    0.9 * np.sin(3.0 * np.pi * x_vec + 0.2) +
    0.7 * np.sin(4.0 * np.pi * x_vec + 1.3) +
    0.5 * np.sin(5.0 * np.pi * x_vec + 0.6) +
    0.4 * np.sin(6.0 * np.pi * x_vec + 1.8) +
    0.3 * np.sin(7.0 * np.pi * x_vec + 0.4)
)
u0_prog /= float(np.max(np.abs(u0_prog)))

# f(t): multi-frequency body force, O(1.2) — dominates smooth eta, strongly modulates shocks
f_prog_t = (
    1.2 * np.sin(2.0 * np.pi * t_vec / T_FINAL) +
    0.6 * np.cos(6.0 * np.pi * t_vec / T_FINAL)
)

u_prog = _simulate(u0_prog, f_t=f_prog_t)
u_x_prog = _central_dx(u_prog)
eta_prog = u_prog * u_x_prog           # nonlinear latent force (no f)
u_x_tvd_prog = _tvd_dx(u_prog)
u_x_tvd_smooth_prog = 0.75 * u_x_tvd_prog + 0.25 * _smooth_periodic(u_x_tvd_prog)
eta_flux_prog = _rusanov_flux_div(u_prog)
eta_tvd_prog = u_prog * u_x_tvd_smooth_prog
# f broadcast over spatial axis: shape (N_x, N_t)
f_prog_grid = np.broadcast_to(f_prog_t[None, :], (N_x, N_t)).copy()
u_t_prog = -eta_prog + f_prog_grid     # full PDE RHS: u_t = -eta + f(t)
u_t_flux_prog = -eta_flux_prog + f_prog_grid


def to_dataframe():
    import pandas as pd

    # meshgrid indexing="xy": shape (N_x, N_t), rows=x, cols=t
    # C-order ravel: x slow, t fast — consistent with u_id[i, j] = u at (x_i, t_j)
    t_idx_grid, x_idx_grid = np.meshgrid(np.arange(N_t), np.arange(N_x), indexing="xy")
    t_grid, x_grid = np.meshgrid(t_vec, x_vec, indexing="xy")

    return pd.DataFrame(
        {
            "t_idx": t_idx_grid.ravel().astype(int),
            "x_idx": x_idx_grid.ravel().astype(int),
            "t": t_grid.ravel(),
            "x": x_grid.ravel(),
            "id_u": u_id.ravel(),
            "id_u_t": u_t_id.ravel(),
            "id_u_t_flux": u_t_flux_id.ravel(),
            "id_u_x": u_x_id.ravel(),
            "id_u_x_tvd": u_x_tvd_id.ravel(),
            "id_u_x_tvd_smooth": u_x_tvd_smooth_id.ravel(),
            "id_eta": eta_id.ravel(),
            "id_eta_flux": eta_flux_id.ravel(),
            "id_eta_tvd": eta_tvd_id.ravel(),
            "id_u_meas": id_u_meas.ravel(),
            "prog_u": u_prog.ravel(),
            "prog_u_t": u_t_prog.ravel(),
            "prog_u_t_flux": u_t_flux_prog.ravel(),
            "prog_u_x": u_x_prog.ravel(),
            "prog_u_x_tvd": u_x_tvd_prog.ravel(),
            "prog_u_x_tvd_smooth": u_x_tvd_smooth_prog.ravel(),
            "prog_eta": eta_prog.ravel(),
            "prog_eta_flux": eta_flux_prog.ravel(),
            "prog_eta_tvd": eta_tvd_prog.ravel(),
            "prog_f": f_prog_grid.ravel(),
        }
    )


def save_csv(path="inviscid_burgers_data.csv"):
    to_dataframe().to_csv(path, index=False)
    print(f"Saved {path} ({N_x * N_t} rows)")


def _heatmap(ax, field, title, cmap="turbo", symmetric=True, clip_pct=99):
    """
    clip_pct-percentile colormap: shock spikes (10-100x larger than smooth
    region) are clipped to color extreme so inter-shock variation is visible.
    """
    if symmetric:
        vmax = float(np.percentile(np.abs(field), clip_pct))
        vmin = -vmax
    else:
        vmin = float(np.percentile(field, 100 - clip_pct))
        vmax = float(np.percentile(field, clip_pct))
    im = ax.imshow(
        field,
        aspect="auto",
        origin="lower",
        extent=[t_vec[0], t_vec[-1], x_vec[0], x_vec[-1]],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title)
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _plot(fields, titles, suptitle, path):
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4))
    if len(fields) == 1:
        axes = [axes]
    fig.suptitle(suptitle)
    for ax, field, title in zip(axes, fields, titles):
        _heatmap(ax, field, title, symmetric=not title.startswith("u("))
    plt.tight_layout()
    if path:
        plt.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def plot_true_states(save_fig_as_id=None, save_fig_as_prog=None):
    _plot(
        [u_id, u_x_id, eta_id],
        [r"u(x,t)", r"u_x(x,t)", r"eta = u u_x"],
        r"Inviscid Burgers identification  [6-mode IC, T=0.80]",
        save_fig_as_id,
    )
    _plot(
        [u_prog, u_x_prog, eta_prog, f_prog_grid],
        [r"u(x,t)", r"u_x(x,t)", r"eta = u u_x", r"f(t) forcing"],
        r"Inviscid Burgers prognosis  [6-mode IC + f(t) forcing, T=0.80]",
        save_fig_as_prog,
    )
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inviscid Burgers data generator")
    parser.add_argument("--csv", default="")
    parser.add_argument("--plot-id", default="")
    parser.add_argument("--plot-prog", default="")
    args = parser.parse_args()

    if args.csv:
        save_csv(args.csv)
    if args.plot_id or args.plot_prog or not args.csv:
        plot_true_states(
            save_fig_as_id=args.plot_id or None,
            save_fig_as_prog=args.plot_prog or None,
        )
