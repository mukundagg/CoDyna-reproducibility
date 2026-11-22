#!/usr/bin/env python3
"""Observation-matched SINDy baselines on the Coulomb (Dupont SDOF) and FitzHugh-Nagumo cases.

Unlike ``codyna/final_experiments/baselines_sindy.py`` (which supplies all four measured channels
``q, qdot, qddot, tau`` on Coulomb), this script restricts every SINDy baseline to the
exact same noisy observed channels, noise scales, and initial conditions seen by CoDyna
in each case (and in ``Codyna_v3.tex``):

  - Coulomb (Dupont SDOF, unknown ``mu`` and ``B``):
      Observes ONLY noisy acceleration ``qddot_meas`` (sigma = 0.05 * std(qddot)) and
      noise-free forcing ``tau`` (plus initial condition ``(q(0), qdot(0))`` matching
      CoDyna's ``x0_id``). No ``q`` or ``qdot`` measurements and no true derivatives are
      provided; ``qdot`` and ``q`` are reconstructed from the noisy acceleration record
      via cumulative trapezoidal integration.
  - FitzHugh-Nagumo (FHN):
      Observes ONLY noisy voltage ``v_meas`` (sigma = 0.01 * rms(v)) and noise-free
      external current ``I_ext`` (plus known linear ``w``-ODE and ``w(0)`` matching
      CoDyna's ``x0_id``). No true ``dv/dt`` or ``w`` trajectories are provided;
      ``dv/dt`` is avoided (weak form) or estimated from ``v_meas`` (Savitzky-Golay / GP).

Ground-truth trajectories, physical constants, splits, and Paper Eq. (31) NRMSE scoring
are loaded directly from the ``codyna`` library:
  - ``codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py``
  - ``codyna/final_experiments/prognosis_comparison/case_pipelines/fitzhugh_nagumo.py``
  - ``codyna.final_experiments.prognosis_comparison.prognosis_runner._fixed_nrmse``

Methods:
  1. weak_sindy : Weak-form SINDy (compactly supported smooth test functions
                  psi(u) = (1 - u^2)^4; direct weak integration of noisy qddot on
                  Coulomb with cumtrapz-reconstructed (q, qdot), and integration by
                  parts against v_meas on FHN).
  2. e_sindy    : Ensemble SINDy (100 bootstrap STLSQ fits, per-term inclusion
                  probability, thresholded-bagging mean and bootstrap SD; cumtrapz
                  state reconstruction on Coulomb, Savitzky-Golay dv/dt on FHN).
  3. gp_sindy   : GP-smoothed SINDy via sklearn GaussianProcessRegressor
                  (ConstantKernel * Matern-5/2 + WhiteKernel). On Coulomb, smooths
                  qddot_meas -> qddot_gp and integrates to (qdot_gp, q_gp); on FHN,
                  smooths v_meas -> (v_gp, vdot_gp) with exact analytic GP derivative
                  and integrates the known linear w-ODE.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

DEFAULT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "baselines_sindy_accel"

METHODS = ("weak_sindy", "e_sindy", "gp_sindy")
CASES = ("coulomb", "fhn")

REPLICATE_COLUMNS = (
    "case",
    "method",
    "seed",
    "coefficient",
    "term_name",
    "truth",
    "estimate",
    "signed_error",
    "abs_error",
    "rel_error",
    "boot_sd",
    "inclusion_prob",
    "exact_support",
    "support",
    "all_inclusion_probs",
    "eta_nrmse_test",
    "eta_nrmse_full",
    "eta_nrmse_prog",
    "eta_visc_nrmse_test",
    "seconds",
)

SUMMARY_COLUMNS = (
    "case",
    "method",
    "coefficient",
    "term_name",
    "truth",
    "n_seeds",
    "mean_estimate",
    "sd_estimate",
    "mean_signed_error",
    "mean_abs_error",
    "rmse_coef",
    "mean_rel_error",
    "mean_boot_sd",
    "mean_inclusion_prob",
    "exact_support_rate",
    "eta_nrmse_test_mean",
    "eta_nrmse_test_sd",
    "eta_nrmse_full_mean",
    "eta_nrmse_full_sd",
    "eta_nrmse_prog_mean",
    "eta_nrmse_prog_sd",
    "eta_visc_nrmse_test_mean",
    "eta_visc_nrmse_test_sd",
    "mean_seconds",
)


def _import_codyna_fixed_nrmse(repo: Path):
    """Import Paper Eq. (31) NRMSE directly from the codyna library."""
    repo = repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from codyna.final_experiments.prognosis_comparison.prognosis_runner import (
        _fixed_nrmse,
    )

    return _fixed_nrmse


def load_case_data(repo: Path, case: str) -> dict[str, Any]:
    """Load case data via the compiled codyna case-pipeline loader."""
    repo = repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    exp_dir = str(Path(__file__).resolve().parent)
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

    from fresh_noise_coefficients import compile_case_sections

    source, load_code, _ = compile_case_sections(repo, case)
    ns: dict[str, Any] = {
        "os": os,
        "sys": sys,
        "Path": Path,
        "seed": 0,
        "__file__": str(source),
        "__name__": "__baselines_sindy_accel__",
    }
    prev_cwd = Path.cwd()
    prev_plot_dir = os.environ.get("CODYNA_PROGNOSIS_PLOT_DIR")
    with tempfile.TemporaryDirectory(prefix=f"codyna_sindy_accel_{case}_") as tmp_dir:
        os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = tmp_dir
        os.chdir(repo)
        try:
            exec(load_code, ns)
        finally:
            os.chdir(prev_cwd)
            if prev_plot_dir is None:
                os.environ.pop("CODYNA_PROGNOSIS_PLOT_DIR", None)
            else:
                os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = prev_plot_dir

    if case == "coulomb":
        df = ns["df"]
        A = float(ns["A"])
        B = float(ns["B"])
        C = float(ns["C"])
        D = float(ns["D"])
        mu_true = float(ns["mu_true"])
        prog_q = df["prog_q"].to_numpy(dtype=np.float64)
        prog_qdot = df["prog_qdot"].to_numpy(dtype=np.float64)
        prog_qddot = df["prog_qddot"].to_numpy(dtype=np.float64)
        prog_eta_visc = df["prog_eta"].to_numpy(dtype=np.float64)
        prog_eta_tot = prog_eta_visc + mu_true * np.abs(C * prog_qddot + D) * np.sign(prog_qdot)
        return {
            "case": "coulomb",
            "source": str(source),
            "csv_path": str(ns["CSV_PATH"]),
            "t": np.asarray(ns["t_vec"], dtype=np.float64),
            "dt": float(ns["dt"]),
            "N": int(ns["N"]),
            "train_idx": int(ns["train_idx"]),
            "A": A,
            "B": B,
            "C": C,
            "D": D,
            "mu_true": mu_true,
            "q_true": np.asarray(ns["x_true"][:, 0], dtype=np.float64),
            "qdot_true": np.asarray(ns["x_true"][:, 1], dtype=np.float64),
            "qddot_true": np.asarray(ns["x_true"][:, 2], dtype=np.float64),
            "tau_true": np.asarray(ns["tau_meas"], dtype=np.float64),
            "eta_visc_true": np.asarray(ns["eta_true"], dtype=np.float64),
            "eta_tot_true": np.asarray(ns["eta_total_true"], dtype=np.float64),
            "prog_q": prog_q,
            "prog_qdot": prog_qdot,
            "prog_qddot": prog_qddot,
            "prog_eta_visc": prog_eta_visc,
            "prog_eta_tot": prog_eta_tot,
            "library_names": ["coulomb", "1", "q", "qdot", "q^2", "q*qdot", "qdot^2"],
            "targets": [("mu", "coulomb", 0, mu_true), ("B", "qdot", 3, B)],
            "true_support": {"coulomb", "qdot"},
        }
    elif case == "fhn":
        return {
            "case": "fhn",
            "source": str(source),
            "csv_path": str(ns["CSV_PATH"]),
            "t": np.asarray(ns["t_vec"], dtype=np.float64),
            "dt": float(ns["dt"]),
            "N": int(ns["N"]),
            "train_idx": int(ns["train_idx"]),
            "A_FHN": float(ns["A_FHN"]),
            "B_FHN": float(ns["B_FHN"]),
            "TAU": float(ns["TAU"]),
            "v_true": np.asarray(ns["id_v"], dtype=np.float64),
            "vdot_true": np.asarray(ns["id_v_dot"], dtype=np.float64),
            "w_true": np.asarray(ns["id_w"], dtype=np.float64),
            "eta_true": np.asarray(ns["id_eta"], dtype=np.float64),
            "I_ext": np.asarray(ns["id_I_ext"], dtype=np.float64),
            "prog_v": np.asarray(ns["prog_v"], dtype=np.float64),
            "prog_eta": np.asarray(ns["prog_eta"], dtype=np.float64),
            "library_names": ["1", "v", "v^2", "v^3", "v^4"],
            "targets": [("c3", "v^3", 3, 1.0 / 3.0)],
            "true_support": {"v^3"},
        }
    raise ValueError(f"Unknown case: {case}")


def coulomb_library(q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray, C: float, D: float) -> np.ndarray:
    """Candidate library for Coulomb total residual force: [|C*qddot+D|*sign(qdot), 1, q, qdot, q^2, q*qdot, qdot^2]."""
    phi_coul = np.abs(C * qddot + D) * np.sign(qdot)
    return np.column_stack([phi_coul, np.ones_like(q), q, qdot, q**2, q * qdot, qdot**2])


def fhn_library(v: np.ndarray) -> np.ndarray:
    """Degree-4 polynomial library matching fitzhugh_nagumo.py MappingModel: [1, v, v^2, v^3, v^4]."""
    return np.column_stack([np.ones_like(v), v, v**2, v**3, v**4])


def reconstruct_kinematics_from_accel(
    qddot: np.ndarray, dt: float, q0: float, qdot0: float
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct (q, qdot) from acceleration alone via cumulative trapezoidal integration."""
    qdot = float(qdot0) + cumulative_trapezoid(qddot, dx=dt, initial=0.0)
    q = float(q0) + cumulative_trapezoid(qdot, dx=dt, initial=0.0)
    return q, qdot


def stlsq_colnorm(
    X: np.ndarray,
    y: np.ndarray,
    rel_threshold: float = 0.05,
    alpha: float = 1e-6,
    max_iter: int = 25,
) -> np.ndarray:
    """Scale-invariant column-normalized Sequential Thresholded Least Squares (STLSQ)."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    _, p = X.shape
    col_norms = np.linalg.norm(X, axis=0)
    col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
    y_norm = float(np.linalg.norm(y))
    if y_norm <= 1e-12:
        return np.zeros(p, dtype=np.float64)

    Xn = X / col_norms
    yn = y / y_norm

    w = np.linalg.lstsq(Xn.T @ Xn + alpha * np.eye(p), Xn.T @ yn, rcond=None)[0]
    for _ in range(max_iter):
        small = np.abs(w) < rel_threshold
        if np.all(small):
            w[:] = 0.0
            break
        w[small] = 0.0
        big = ~small
        Xb = Xn[:, big]
        wb = np.linalg.lstsq(Xb.T @ Xb + alpha * np.eye(Xb.shape[1]), Xb.T @ yn, rcond=None)[0]
        w_new = np.zeros(p, dtype=np.float64)
        w_new[big] = wb
        if np.allclose(w_new, w, rtol=1e-11, atol=1e-12):
            w = w_new
            break
        w = w_new
    return w * (y_norm / col_norms)


def weak_form_weights(K_pts: int, dt: float, p: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature weights for compactly supported smooth test function psi(u) = (1 - u^2)^p and dpsi/dt."""
    u = np.linspace(-1.0, 1.0, K_pts)
    half_width = 0.5 * (K_pts - 1) * dt
    psi = (1.0 - u**2) ** p
    dpsi_dt = (-2.0 * p * u * ((1.0 - u**2) ** (p - 1))) / half_width
    trap = np.full(K_pts, dt, dtype=np.float64)
    trap[0] *= 0.5
    trap[-1] *= 0.5
    norm = float(np.sum(psi * trap))
    return (psi * trap) / norm, (dpsi_dt * trap) / norm


def integrate_fhn_w(t: np.ndarray, v: np.ndarray, w0: float, a: float, b: float, tau: float) -> np.ndarray:
    """Reconstruct recovery variable w(t) from v(t) via the known linear ODE tau*dw/dt + b*w = v + a."""
    w = np.zeros_like(v, dtype=np.float64)
    w[0] = float(w0)
    lam = b / tau
    for k in range(len(t) - 1):
        h = float(t[k + 1] - t[k])
        e = math.exp(-lam * h)
        v_mid = 0.5 * (float(v[k]) + float(v[k + 1]))
        w[k + 1] = e * w[k] + ((1.0 - e) / b) * (v_mid + a)
    return w


def gp_smooth_1d(
    t: np.ndarray,
    y: np.ndarray,
    noise_var_init: float,
    *,
    block_len: int = 500,
    pad: int = 150,
    fit_subsample: int = 600,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth 1D noisy signal with sklearn GPR (Matern-5/2 + WhiteKernel) and exact analytic 1st derivative."""
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(t)
    dt = float(t[1] - t[0])
    m = min(n, fit_subsample)

    y_mean = float(np.mean(y))
    y_std = float(np.std(y))
    if y_std <= 1e-12:
        y_std = 1.0

    wn_init = max(noise_var_init / (y_std**2), 1e-8)
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=max(5.0 * dt, 0.1), length_scale_bounds=(dt, 25.0), nu=2.5)
        + WhiteKernel(noise_level=wn_init, noise_level_bounds=(1e-10, 1.0))
    )
    gpr_hp = GaussianProcessRegressor(
        kernel=kernel,
        optimizer="fmin_l_bfgs_b",
        n_restarts_optimizer=2,
        random_state=int(seed),
    )
    gpr_hp.fit(t[:m, None], (y[:m] - y_mean) / y_std)
    opt_kernel = gpr_hp.kernel_
    c_val = float(opt_kernel.k1.k1.constant_value)
    ell = float(opt_kernel.k1.k2.length_scale)

    yhat = np.zeros(n, dtype=np.float64)
    dyhat = np.zeros(n, dtype=np.float64)
    gpr_blk = GaussianProcessRegressor(kernel=opt_kernel, optimizer=None)
    s5 = math.sqrt(5.0)
    coeff_d = -c_val * (5.0 / (3.0 * ell**2))

    for start in range(0, n, block_len):
        end = min(n, start + block_len)
        b_start = max(0, start - pad)
        b_end = min(n, end + pad)
        tb = t[b_start:b_end, None]
        yb = (y[b_start:b_end] - y_mean) / y_std
        gpr_blk.fit(tb, yb)
        alpha_vec = np.asarray(gpr_blk.alpha_, dtype=np.float64).ravel()

        t_eval = t[start:end]
        diff = t_eval[:, None] - tb[:, 0][None, :]
        r = np.abs(diff)
        u = s5 * r / ell
        exp_neg_u = np.exp(-u)
        K_mat = c_val * (1.0 + u + (u**2) / 3.0) * exp_neg_u
        dK_mat = coeff_d * diff * (1.0 + u) * exp_neg_u

        yhat[start:end] = y_mean + y_std * (K_mat @ alpha_vec)
        dyhat[start:end] = y_std * (dK_mat @ alpha_vec)

    return yhat, dyhat


def fit_ensemble_sindy(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_bootstrap: int = 100,
    rel_threshold: float = 0.05,
    inclusion_threshold: float = 0.5,
    rng_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run E-SINDy with n_bootstrap row-resampling STLSQ fits.

    Returns (coef_bagged, boot_sd, inclusion_prob). Terms with inclusion_prob < inclusion_threshold
    are zeroed in coef_bagged (thresholded bagging, Fasel et al. 2022).
    """
    n, p = X.shape
    brng = np.random.default_rng(rng_seed)
    boots = np.zeros((n_bootstrap, p), dtype=np.float64)
    for b_idx in range(n_bootstrap):
        idx = brng.integers(0, n, size=n)
        boots[b_idx] = stlsq_colnorm(X[idx], y[idx], rel_threshold=rel_threshold)
    inclusion_prob = np.mean(boots != 0.0, axis=0)
    boot_mean = np.mean(boots, axis=0)
    boot_sd = np.std(boots, axis=0, ddof=1)
    coef_bagged = np.where(inclusion_prob >= inclusion_threshold, boot_mean, 0.0)
    return coef_bagged, boot_sd, inclusion_prob


def evaluate_coulomb_seed(
    data: dict[str, Any],
    seed: int,
    fixed_nrmse: Any,
    *,
    n_bootstrap: int = 100,
    rel_threshold: float = 0.05,
    weak_k: int = 81,
    weak_stride: int = 10,
) -> list[dict[str, Any]]:
    """Evaluate all 3 SINDy baselines on Coulomb using ONLY CoDyna's observed channels.

    Observed inputs (matching dupont_unknown_mu.py & Codyna_v3.tex Section 9):
      - noisy acceleration qdd_m = qdd_true + N(0, (0.05 * std(qdd_true))^2)
      - noise-free applied forcing tau_true
      - initial conditions (q(0), qdot(0)) matching CoDyna's x0_id
    No q or qdot observations and no true derivatives are passed to any method.
    """
    t = data["t"]
    dt = data["dt"]
    tr = data["train_idx"]
    A, C, D = data["A"], data["C"], data["D"]
    q_t, qd_t, qdd_t = data["q_true"], data["qdot_true"], data["qddot_true"]
    tau_t = data["tau_true"]
    eta_tot_t, eta_visc_t = data["eta_tot_true"], data["eta_visc_true"]

    # Initial condition known to CoDyna (x0_id in dupont_unknown_mu.py)
    q0 = float(q_t[0])
    qd0 = float(qd_t[0])

    # Fresh Gaussian observation noise ONLY on the observed acceleration channel (5% std)
    rng = np.random.default_rng(seed)
    sig_qdd = 0.05 * float(np.std(qdd_t))
    qdd_m = qdd_t + rng.normal(0.0, sig_qdd, len(t))
    qdd_m_tr = qdd_m[:tr]
    tau_tr = tau_t[:tr]

    # Clean reference libraries for evaluation ONLY (never used during fitting)
    Theta_full_clean = coulomb_library(q_t, qd_t, qdd_t, C, D)
    Theta_test_clean = Theta_full_clean[tr:]
    Theta_prog_clean = coulomb_library(data["prog_q"], data["prog_qdot"], data["prog_qddot"], C, D)

    rows: list[dict[str, Any]] = []
    lib_names = data["library_names"]
    true_support = data["true_support"]

    # 1. Weak-form SINDy (reconstruct q, qdot by integrating noisy qddot_meas)
    t0 = perf_counter()
    q_int, qd_int = reconstruct_kinematics_from_accel(qdd_m_tr, dt, q0, qd0)
    Theta_int_tr = coulomb_library(q_int, qd_int, qdd_m_tr, C, D)
    w_psi, _ = weak_form_weights(weak_k, dt, p=4)
    starts = np.arange(0, tr - weak_k + 1, weak_stride)
    G = np.empty((len(starts), len(lib_names)), dtype=np.float64)
    b = np.empty(len(starts), dtype=np.float64)
    rhs_weak_tr = tau_tr - A * qdd_m_tr
    for i, s_idx in enumerate(starts):
        sl = slice(s_idx, s_idx + weak_k)
        b[i] = float(np.dot(w_psi, rhs_weak_tr[sl]))
        G[i] = w_psi @ Theta_int_tr[sl]
    coef_weak = stlsq_colnorm(G, b, rel_threshold=rel_threshold)
    sec_weak = perf_counter() - t0
    inc_weak = (coef_weak != 0.0).astype(np.float64)
    sd_weak = np.full(len(lib_names), math.nan, dtype=np.float64)

    # 2. Ensemble SINDy (100 bootstrap fits on cumtrapz-reconstructed states from qddot_meas)
    t0 = perf_counter()
    q_es, qd_es = reconstruct_kinematics_from_accel(qdd_m_tr, dt, q0, qd0)
    Theta_es_tr = coulomb_library(q_es, qd_es, qdd_m_tr, C, D)
    y_es_tr = tau_tr - A * qdd_m_tr
    coef_esindy, sd_esindy, inc_esindy = fit_ensemble_sindy(
        Theta_es_tr,
        y_es_tr,
        n_bootstrap=n_bootstrap,
        rel_threshold=rel_threshold,
        inclusion_threshold=0.5,
        rng_seed=10_000 + seed,
    )
    sec_esindy = perf_counter() - t0

    # 3. GP-SINDy (GP-smooth observed qddot_meas -> integrate qddot_gp for qdot_gp, q_gp)
    t0 = perf_counter()
    qdd_gp, _ = gp_smooth_1d(t[:tr], qdd_m_tr, sig_qdd**2, seed=seed)
    q_gp, qd_gp = reconstruct_kinematics_from_accel(qdd_gp, dt, q0, qd0)
    Theta_gp_tr = coulomb_library(q_gp, qd_gp, qdd_gp, C, D)
    y_gp_tr = tau_tr - A * qdd_gp
    coef_gp = stlsq_colnorm(Theta_gp_tr, y_gp_tr, rel_threshold=rel_threshold)
    sec_gp = perf_counter() - t0
    inc_gp = (coef_gp != 0.0).astype(np.float64)
    sd_gp = np.full(len(lib_names), math.nan, dtype=np.float64)

    for method, coef, boot_sd, inc_prob, elapsed in (
        ("weak_sindy", coef_weak, sd_weak, inc_weak, sec_weak),
        ("e_sindy", coef_esindy, sd_esindy, inc_esindy, sec_esindy),
        ("gp_sindy", coef_gp, sd_gp, inc_gp, sec_gp),
    ):
        active = [lib_names[j] for j in range(len(lib_names)) if coef[j] != 0.0]
        exact_sup = set(active) == true_support
        eta_pred_test = Theta_test_clean @ coef
        eta_pred_full = Theta_full_clean @ coef
        eta_pred_prog = Theta_prog_clean @ coef
        # Residual non-Coulomb force (cols 1..) vs viscous damping B*qdot
        eta_visc_pred_test = Theta_test_clean[:, 1:] @ coef[1:]

        nrmse_test = fixed_nrmse(eta_pred_test, eta_tot_t[tr:])
        nrmse_full = fixed_nrmse(eta_pred_full, eta_tot_t)
        nrmse_prog = fixed_nrmse(eta_pred_prog, data["prog_eta_tot"])
        visc_nrmse_test = fixed_nrmse(eta_visc_pred_test, eta_visc_t[tr:])
        inc_str = ";".join(f"{lib_names[j]}:{inc_prob[j]:.2f}" for j in range(len(lib_names)))

        for coeff_name, term_name, idx, truth in data["targets"]:
            est = float(coef[idx])
            s_err = est - truth
            a_err = abs(s_err)
            rows.append(
                {
                    "case": "coulomb",
                    "method": method,
                    "seed": seed,
                    "coefficient": coeff_name,
                    "term_name": term_name,
                    "truth": truth,
                    "estimate": est,
                    "signed_error": s_err,
                    "abs_error": a_err,
                    "rel_error": a_err / abs(truth),
                    "boot_sd": float(boot_sd[idx]),
                    "inclusion_prob": float(inc_prob[idx]),
                    "exact_support": exact_sup,
                    "support": "|".join(active),
                    "all_inclusion_probs": inc_str,
                    "eta_nrmse_test": nrmse_test,
                    "eta_nrmse_full": nrmse_full,
                    "eta_nrmse_prog": nrmse_prog,
                    "eta_visc_nrmse_test": visc_nrmse_test,
                    "seconds": elapsed,
                }
            )
    return rows


def evaluate_fhn_seed(
    data: dict[str, Any],
    seed: int,
    fixed_nrmse: Any,
    *,
    n_bootstrap: int = 100,
    rel_threshold: float = 0.05,
    weak_k: int = 31,
    weak_stride: int = 5,
    savgol_window: int = 7,
    savgol_poly: int = 3,
) -> list[dict[str, Any]]:
    """Evaluate all 3 SINDy baselines on FHN using ONLY CoDyna's observed channels.

    Observed inputs (matching fitzhugh_nagumo.py & Codyna_v3.tex Section 10):
      - noisy voltage v_m = v_true + N(0, (0.01 * rms(v_true))^2)
      - known external current I_ext and known linear w-ODE from w(0)
    No true dv/dt or w trajectories are passed to any method.
    """
    t = data["t"]
    dt = data["dt"]
    tr = data["train_idx"]
    a_fhn, b_fhn, tau = data["A_FHN"], data["B_FHN"], data["TAU"]
    v_t, w_t, eta_t, I_ext = data["v_true"], data["w_true"], data["eta_true"], data["I_ext"]

    w0 = float(w_t[0])

    # Fresh Gaussian observation noise matching fitzhugh_nagumo_bifurcation.py (1% RMS of v)
    rng = np.random.default_rng(seed)
    sig_v = 0.01 * float(np.sqrt(np.mean(v_t**2)))
    v_m = v_t + rng.normal(0.0, sig_v, len(t))
    v_m_tr = v_m[:tr]
    t_tr = t[:tr]
    I_ext_tr = I_ext[:tr]

    # Clean reference libraries for evaluation ONLY (never used during fitting)
    Theta_full_clean = fhn_library(v_t)
    Theta_test_clean = Theta_full_clean[tr:]
    Theta_prog_clean = fhn_library(data["prog_v"])
    Theta_meas_tr = fhn_library(v_m_tr)

    rows: list[dict[str, Any]] = []
    lib_names = data["library_names"]
    true_support = data["true_support"]

    # 1. Weak-form SINDy (integrate dv/dt by parts against psi'; reconstruct w from v_m)
    t0 = perf_counter()
    w_m_tr = integrate_fhn_w(t_tr, v_m_tr, w0, a_fhn, b_fhn, tau)
    w_psi, w_dpsi = weak_form_weights(weak_k, dt, p=4)
    starts = np.arange(0, tr - weak_k + 1, weak_stride)
    G = np.empty((len(starts), len(lib_names)), dtype=np.float64)
    b = np.empty(len(starts), dtype=np.float64)
    for i, s_idx in enumerate(starts):
        sl = slice(s_idx, s_idx + weak_k)
        # eta = v - w + I - dv/dt => int psi*eta = int psi*(v - w + I) + int psi'*v
        b[i] = float(np.dot(w_psi, v_m_tr[sl] - w_m_tr[sl] + I_ext_tr[sl]) + np.dot(w_dpsi, v_m_tr[sl]))
        G[i] = w_psi @ Theta_meas_tr[sl]
    coef_weak = stlsq_colnorm(G, b, rel_threshold=rel_threshold)
    sec_weak = perf_counter() - t0
    inc_weak = (coef_weak != 0.0).astype(np.float64)
    sd_weak = np.full(len(lib_names), math.nan, dtype=np.float64)

    # 2. Ensemble SINDy (100 bootstrap fits; Savitzky-Golay dv/dt from v_m; w from v_m)
    t0 = perf_counter()
    w_es_tr = integrate_fhn_w(t_tr, v_m_tr, w0, a_fhn, b_fhn, tau)
    vdot_sg = savgol_filter(v_m_tr, window_length=savgol_window, polyorder=savgol_poly, deriv=1, delta=dt)
    y_meas_tr = v_m_tr - w_es_tr + I_ext_tr - vdot_sg
    coef_esindy, sd_esindy, inc_esindy = fit_ensemble_sindy(
        Theta_meas_tr,
        y_meas_tr,
        n_bootstrap=n_bootstrap,
        rel_threshold=rel_threshold,
        inclusion_threshold=0.5,
        rng_seed=20_000 + seed,
    )
    sec_esindy = perf_counter() - t0

    # 3. GP-smoothed derivatives SINDy (sklearn GPR on v_m -> analytic dv/dt; w from v_gp)
    t0 = perf_counter()
    v_gp, vdot_gp = gp_smooth_1d(t_tr, v_m_tr, sig_v**2, seed=seed)
    w_gp = integrate_fhn_w(t_tr, v_gp, w0, a_fhn, b_fhn, tau)
    Theta_gp_tr = fhn_library(v_gp)
    y_gp_tr = v_gp - w_gp + I_ext_tr - vdot_gp
    coef_gp = stlsq_colnorm(Theta_gp_tr, y_gp_tr, rel_threshold=rel_threshold)
    sec_gp = perf_counter() - t0
    inc_gp = (coef_gp != 0.0).astype(np.float64)
    sd_gp = np.full(len(lib_names), math.nan, dtype=np.float64)

    for method, coef, boot_sd, inc_prob, elapsed in (
        ("weak_sindy", coef_weak, sd_weak, inc_weak, sec_weak),
        ("e_sindy", coef_esindy, sd_esindy, inc_esindy, sec_esindy),
        ("gp_sindy", coef_gp, sd_gp, inc_gp, sec_gp),
    ):
        active = [lib_names[j] for j in range(len(lib_names)) if coef[j] != 0.0]
        exact_sup = set(active) == true_support
        eta_pred_test = Theta_test_clean @ coef
        eta_pred_full = Theta_full_clean @ coef
        eta_pred_prog = Theta_prog_clean @ coef

        nrmse_test = fixed_nrmse(eta_pred_test, eta_t[tr:])
        nrmse_full = fixed_nrmse(eta_pred_full, eta_t)
        nrmse_prog = fixed_nrmse(eta_pred_prog, data["prog_eta"])
        inc_str = ";".join(f"{lib_names[j]}:{inc_prob[j]:.2f}" for j in range(len(lib_names)))

        for coeff_name, term_name, idx, truth in data["targets"]:
            est = float(coef[idx])
            s_err = est - truth
            a_err = abs(s_err)
            rows.append(
                {
                    "case": "fhn",
                    "method": method,
                    "seed": seed,
                    "coefficient": coeff_name,
                    "term_name": term_name,
                    "truth": truth,
                    "estimate": est,
                    "signed_error": s_err,
                    "abs_error": a_err,
                    "rel_error": a_err / abs(truth),
                    "boot_sd": float(boot_sd[idx]),
                    "inclusion_prob": float(inc_prob[idx]),
                    "exact_support": exact_sup,
                    "support": "|".join(active),
                    "all_inclusion_probs": inc_str,
                    "eta_nrmse_test": nrmse_test,
                    "eta_nrmse_full": nrmse_full,
                    "eta_nrmse_prog": nrmse_prog,
                    "eta_visc_nrmse_test": nrmse_test,
                    "seconds": elapsed,
                }
            )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate replicate rows by (case, method, coefficient)."""
    keys: list[tuple[str, str, str]] = []
    for r in rows:
        k = (str(r["case"]), str(r["method"]), str(r["coefficient"]))
        if k not in keys:
            keys.append(k)

    summaries: list[dict[str, Any]] = []
    for case, method, coeff in keys:
        grp = [r for r in rows if r["case"] == case and r["method"] == method and r["coefficient"] == coeff]
        n = len(grp)
        truth = float(grp[0]["truth"])
        term_name = str(grp[0]["term_name"])
        ests = np.array([float(r["estimate"]) for r in grp], dtype=np.float64)
        s_errs = np.array([float(r["signed_error"]) for r in grp], dtype=np.float64)
        a_errs = np.array([float(r["abs_error"]) for r in grp], dtype=np.float64)
        r_errs = np.array([float(r["rel_error"]) for r in grp], dtype=np.float64)
        boot_sds = np.array([float(r["boot_sd"]) for r in grp], dtype=np.float64)
        incs = np.array([float(r["inclusion_prob"]) for r in grp], dtype=np.float64)
        exacts = np.array([1.0 if bool(r["exact_support"]) else 0.0 for r in grp], dtype=np.float64)
        nrmse_te = np.array([float(r["eta_nrmse_test"]) for r in grp], dtype=np.float64)
        nrmse_fu = np.array([float(r["eta_nrmse_full"]) for r in grp], dtype=np.float64)
        nrmse_pr = np.array([float(r["eta_nrmse_prog"]) for r in grp], dtype=np.float64)
        nrmse_vi = np.array([float(r["eta_visc_nrmse_test"]) for r in grp], dtype=np.float64)
        secs = np.array([float(r["seconds"]) for r in grp], dtype=np.float64)

        finite_bsd = boot_sds[np.isfinite(boot_sds)]
        mean_bsd = float(np.mean(finite_bsd)) if finite_bsd.size else math.nan

        summaries.append(
            {
                "case": case,
                "method": method,
                "coefficient": coeff,
                "term_name": term_name,
                "truth": truth,
                "n_seeds": n,
                "mean_estimate": float(np.mean(ests)),
                "sd_estimate": float(np.std(ests, ddof=1)) if n > 1 else math.nan,
                "mean_signed_error": float(np.mean(s_errs)),
                "mean_abs_error": float(np.mean(a_errs)),
                "rmse_coef": float(np.sqrt(np.mean(s_errs**2))),
                "mean_rel_error": float(np.mean(r_errs)),
                "mean_boot_sd": mean_bsd,
                "mean_inclusion_prob": float(np.mean(incs)),
                "exact_support_rate": float(np.mean(exacts)),
                "eta_nrmse_test_mean": float(np.mean(nrmse_te)),
                "eta_nrmse_test_sd": float(np.std(nrmse_te, ddof=1)) if n > 1 else math.nan,
                "eta_nrmse_full_mean": float(np.mean(nrmse_fu)),
                "eta_nrmse_full_sd": float(np.std(nrmse_fu, ddof=1)) if n > 1 else math.nan,
                "eta_nrmse_prog_mean": float(np.mean(nrmse_pr)),
                "eta_nrmse_prog_sd": float(np.std(nrmse_pr, ddof=1)) if n > 1 else math.nan,
                "eta_visc_nrmse_test_mean": float(np.mean(nrmse_vi)),
                "eta_visc_nrmse_test_sd": float(np.std(nrmse_vi, ddof=1)) if n > 1 else math.nan,
                "mean_seconds": float(np.mean(secs)),
            }
        )
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        default=DEFAULT_REPO,
        help=f"Path to CoDyna-reproducibility repo (default: {DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=10,
        help="Number of independent noise seeds 0..N-1 per case (default: 10).",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=100,
        help="Number of bootstrap fits for E-SINDy (default: 100).",
    )
    parser.add_argument(
        "--rel-threshold",
        type=float,
        default=0.05,
        help="Column-normalized STLSQ threshold (default: 0.05).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUT_DIR}).",
    )
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    started_all = perf_counter()
    print(
        f"Loading case data and _fixed_nrmse from codyna library at {repo}...",
        flush=True,
    )
    fixed_nrmse = _import_codyna_fixed_nrmse(repo)
    coulomb_data = load_case_data(repo, "coulomb")
    fhn_data = load_case_data(repo, "fhn")

    all_rows: list[dict[str, Any]] = []
    for seed in range(args.n_seeds):
        c_rows = evaluate_coulomb_seed(
            coulomb_data,
            seed,
            fixed_nrmse,
            n_bootstrap=args.n_bootstrap,
            rel_threshold=args.rel_threshold,
        )
        all_rows.extend(c_rows)
        print(
            f"[coulomb seed={seed:02d}] "
            + " | ".join(
                f"{m}: mu={next(r['estimate'] for r in c_rows if r['method']==m and r['coefficient']=='mu'):.4f}, "
                f"B={next(r['estimate'] for r in c_rows if r['method']==m and r['coefficient']=='B'):.4f}, "
                f"sup={next(r['support'] for r in c_rows if r['method']==m and r['coefficient']=='mu')}, "
                f"nrmse={next(r['eta_nrmse_test'] for r in c_rows if r['method']==m and r['coefficient']=='mu'):.4f}"
                for m in METHODS
            ),
            flush=True,
        )

    for seed in range(args.n_seeds):
        f_rows = evaluate_fhn_seed(
            fhn_data,
            seed,
            fixed_nrmse,
            n_bootstrap=args.n_bootstrap,
            rel_threshold=args.rel_threshold,
        )
        all_rows.extend(f_rows)
        print(
            f"[fhn     seed={seed:02d}] "
            + " | ".join(
                f"{m}: c3={next(r['estimate'] for r in f_rows if r['method']==m):.5f}, "
                f"sup={next(r['support'] for r in f_rows if r['method']==m)}, "
                f"nrmse={next(r['eta_nrmse_test'] for r in f_rows if r['method']==m):.5f}"
                for m in METHODS
            ),
            flush=True,
        )

    case_ord = {c: i for i, c in enumerate(CASES)}
    meth_ord = {m: i for i, m in enumerate(METHODS)}
    coeff_ord = {"mu": 0, "B": 1, "c3": 0}
    all_rows.sort(
        key=lambda r: (
            case_ord[r["case"]],
            meth_ord[r["method"]],
            int(r["seed"]),
            coeff_ord[r["coefficient"]],
        )
    )

    replicates_csv = out_dir / "replicates.csv"
    summary_csv = out_dir / "summary.csv"

    with replicates_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPLICATE_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = summarize(all_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(
        f"\nCompleted {args.n_seeds} seeds x 2 cases x 3 methods in {perf_counter() - started_all:.1f}s.",
        flush=True,
    )
    for s in summary_rows:
        bsd = f", boot_sd={s['mean_boot_sd']:.5f}" if np.isfinite(s["mean_boot_sd"]) else ""
        print(
            f"{s['case']:7s} | {s['method']:10s} | {s['coefficient']:2s} (truth={s['truth']:.4f}): "
            f"est={s['mean_estimate']:.5f}+/-{s['sd_estimate']:.5f} (bias={s['mean_signed_error']:+.5f}, "
            f"MAE={s['mean_abs_error']:.5f}, rel={100*s['mean_rel_error']:.2f}%{bsd}, "
            f"inc={s['mean_inclusion_prob']:.2f}, exact_sup={100*s['exact_support_rate']:.0f}%) | "
            f"eta_nrmse test={s['eta_nrmse_test_mean']:.5f}+/-{s['eta_nrmse_test_sd']:.5f}, "
            f"prog={s['eta_nrmse_prog_mean']:.5f}+/-{s['eta_nrmse_prog_sd']:.5f}",
            flush=True,
        )
    print(f"Saved:\n  {replicates_csv}\n  {summary_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
