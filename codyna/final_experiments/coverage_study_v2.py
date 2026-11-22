#!/usr/bin/env python3
"""Coverage study v2 for the Coulomb (Dupont SDOF unknown-mu) CoDyna pipeline.

Template: `codyna/final_experiments/coverage_study.py (compiles the exact load/fit blocks of
codyna/final_experiments/prognosis_comparison/case_pipelines/dupont_unknown_mu.py).

Per observation-noise draw (seeds 0..N-1), computes four estimators for mu (0.5)
and B (2.0):
  1. plain_raw  : Unmodified CoDyna mapper posterior on smoother mean (sigma_delta=1, n_eff=T).
  2. plain_cal  : Plain mapper mean with posterior_sd calibrated by empirical
                  sigma_delta and residual autocorrelation effective sample size n_eff.
  3. pooled_raw : Smoother-draw refit estimator (K=20 trajectories sampled from the
                  joint smoother posterior via Forward Filtering Backward Sampling
                  across K hyperparameter draws, refitting CoDyna's MappingModel on
                  each), pooled by Rubin's rule using raw within-draw variance.
  4. pooled_cal : Same K=20 smoother-draw refit estimator pooled by Rubin's rule
                  using sigma_delta + n_eff-calibrated within-draw variance.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import multiprocessing as mp
import os
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

DEFAULT_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "results" / "coverage_v2"

COEFFICIENTS: tuple[tuple[str, float, str | None], ...] = (
    ("mu", 0.5, None),
    ("B", 2.0, "q"),
)

ESTIMATORS: tuple[str, ...] = (
    "plain_raw",
    "plain_cal",
    "pooled_raw",
    "pooled_cal",
)

DRAW_COLUMNS = (
    "case",
    "seed",
    "fit_seed",
    "k_smoother_draws",
    "estimator",
    "generator_sd",
    "record_sd",
    "coefficient",
    "truth",
    "mean",
    "posterior_sd",
    "within_sd",
    "between_sd",
    "sigma_delta_norm",
    "sigma_delta_phys",
    "tau_int",
    "n_eff",
    "sd_scale_factor",
    "lower_2sd",
    "upper_2sd",
    "within_2sd",
    "z_score",
    "k_ok",
    "status",
    "support",
    "loss_final",
    "seconds",
    "error",
)

SUMMARY_COLUMNS = (
    "case",
    "estimator",
    "coefficient",
    "truth",
    "n_draws",
    "n_ok",
    "mean_of_means",
    "bias",
    "rel_bias_pct",
    "empirical_sd",
    "mean_posterior_sd",
    "median_posterior_sd",
    "empirical_sd_over_reported_sd",
    "within_2sd_count",
    "within_2sd_rate",
    "mean_within_sd",
    "mean_between_sd",
    "mean_sigma_delta_norm",
    "mean_tau_int",
    "mean_n_eff",
)


def compute_autocorr_neff(
    residuals: np.ndarray, max_lag: int | None = None
) -> tuple[float, float, int]:
    """Compute integrated autocorrelation time (Geyer Initial Positive Sequence)
    and effective sample size n_eff = N / tau_int for a 1D residual series."""
    r = np.asarray(residuals, dtype=np.float64).reshape(-1)
    n = r.size
    if n < 4:
        return 1.0, float(n), 0
    r = r - np.mean(r)
    var = float(np.dot(r, r))
    if var <= 0.0 or not np.isfinite(var):
        return 1.0, float(n), 0

    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(r, n=nfft)
    acf_full = np.fft.irfft(f * np.conj(f), n=nfft)[:n]
    acf = acf_full / acf_full[0]

    limit = min(n // 2, max_lag if max_lag is not None else n // 2)
    tau = 1.0
    lags_used = 0
    h = 1
    while h + 1 <= limit:
        pair_sum = float(acf[h] + acf[h + 1])
        if pair_sum <= 0.0:
            break
        tau += 2.0 * pair_sum
        lags_used = h + 1
        h += 2
    tau = max(1.0, float(tau))
    n_eff = float(n) / tau
    return tau, n_eff, lags_used


def _sample_smoother_trajectories_ffbs(
    dec_id: Any,
    y_meas_id: np.ndarray,
    param_samples_id: dict[str, Any],
    x0_id: Any,
    P0_id: Any,
    dt: float,
    k_draws: int,
    rng_seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample K trajectories from the joint smoother posterior p(z_{0:T-1} | y_{0:T-1})
    by selecting K hyperparameter draws from SVI posterior_params and running exact
    Forward Filtering Backward Sampling (FFBS) using CoDyna's Decoder & SquareRootKF.

    Returns:
      z_draws  : (K, T, 4) sampled latent state trajectories
      P_smooth : (K, T, 4, 4) smoother marginal covariances per hyperparameter draw
    """
    import jax
    import jax.numpy as jnp
    from codyna.estimators.square_root_kalman import _chol_psd, _sym

    l_samples = np.asarray(param_samples_id["lambda_samples"], dtype=np.float64)
    s_samples = np.asarray(param_samples_id["sigma_samples"], dtype=np.float64)
    n_avail = l_samples.shape[0]
    rng = np.random.default_rng(rng_seed)
    idx = rng.choice(n_avail, size=k_draws, replace=(k_draws > n_avail))

    l_sub = jnp.asarray(l_samples[idx], dtype=jnp.float64)
    s_sub = jnp.asarray(s_samples[idx], dtype=jnp.float64)
    y_j = jnp.asarray(y_meas_id, dtype=jnp.float64)
    R_stable = _sym(dec_id.R) + jnp.eye(dec_id.R.shape[-1], dtype=jnp.float64) * dec_id.jitter
    P0_eff = P0_id * 1e-15
    dim_comp = l_sub.shape[-1]
    corr_I = jnp.eye(dim_comp, dtype=jnp.float64)
    jitter = float(dec_id.kf.jitter)

    # Pre-draw standard normal innovations for all K trajectories: (K, T, 4)
    T = y_meas_id.shape[0]
    eps_all = jnp.asarray(rng.standard_normal((k_draws, T, 4)), dtype=jnp.float64)

    def _one_ffbs(l_k, s_k, eps_k):
        A, Qd = dec_id.library.get_discretized_composition(
            lmbdas=l_k,
            sigmas=s_k,
            cholesky_noise_factor=corr_I,
            dt=float(dt),
        )
        Qd_stable = _sym(Qd) + jnp.eye(Qd.shape[-1], dtype=jnp.float64) * dec_id.qd_jitter
        out = dec_id.kf.smooth(
            A=A,
            Qd=Qd_stable,
            y=y_j,
            H=dec_id.H,
            R=R_stable,
            x0=x0_id,
            P0=P0_eff,
        )
        x_filt = out["x_hist"]        # (T, n)
        P_filt = out["P_hist"]        # (T, n, n)
        x_pred = out["x_pred_hist"]   # (T, n)
        P_pred = out["P_pred_hist"]   # (T, n, n)
        P_sm = out["P_smooth"]        # (T, n, n)

        n = A.shape[0]
        I_n = jnp.eye(n, dtype=jnp.float64)

        # Sample terminal state z_{T-1} ~ N(x_filt[-1], P_filt[-1])
        L_T = _chol_psd(P_filt[-1], jitter=jitter)
        z_T = x_filt[-1] + L_T @ eps_k[-1]

        def backward_step(z_next, inputs):
            x_f, P_f, x_p_next, P_p_next, eps_t = inputs
            P_p_safe = _sym(P_p_next) + I_n * jitter
            Cross = P_f @ A.T
            G = jnp.linalg.solve(P_p_safe, Cross.T).T
            mean_t = x_f + G @ (z_next - x_p_next)
            # Conditional covariance: P_f - G @ P_p_next @ G.T (guaranteed PSD up to roundoff)
            V_t = _sym(P_f - G @ P_p_next @ G.T)
            L_t = _chol_psd(V_t, jitter=jitter)
            z_t = mean_t + L_t @ eps_t
            return z_t, z_t

        inputs = (
            x_filt[:-1][::-1],
            P_filt[:-1][::-1],
            x_pred[1:][::-1],
            P_pred[1:][::-1],
            eps_k[:-1][::-1],
        )
        _, z_rev = jax.lax.scan(backward_step, z_T, inputs)
        z_traj = jnp.concatenate([z_rev[::-1], z_T[None, :]], axis=0)
        return z_traj[:, :4], P_sm[:, :4, :4]

    z_draws, P_smooth = jax.vmap(_one_ffbs)(l_sub, s_sub, eps_all)
    return np.asarray(z_draws, dtype=np.float64), np.asarray(P_smooth, dtype=np.float64)


def _calibrate_mapper_result(
    mapper_res: Any,
    traj: np.ndarray,
    cov_traj: np.ndarray,
    dupont_phi_fn: Any,
) -> dict[str, Any]:
    """Compute raw and (sigma_delta, n_eff)-calibrated coefficient posteriors
    from a CoDyna MapperResult fitted on trajectory `traj` (T, 4) with marginal
    covariances `cov_traj` (T, 4, 4).
    """
    from codyna.model.map import bayesian_linear_refit

    support = list(mapper_res.active_names)
    eta_hat = np.asarray(traj[:, 3], dtype=np.float64)
    w_eta = 1.0 / np.maximum(np.asarray(cov_traj[:, 3, 3], dtype=np.float64), 1e-12)
    w_norm = w_eta / max(float(np.mean(w_eta)), 1e-12)
    T = eta_hat.size

    Phi = np.asarray(dupont_phi_fn(traj), dtype=np.float64).reshape(T, -1)
    known_dim = int(mapper_res.known_dim)

    # Reconstruct exact selected joint design matrix J = [Phi | C_sel] from CoDyna's mapper
    m_inner = mapper_res.mapper
    X_feat = np.asarray(traj[:, mapper_res.state_indices], dtype=np.float64)
    C_sel = m_inner._selected_closure_matrix(X_feat)
    J = m_inner._joint_design(Phi, C_sel)
    coef_joint = np.asarray(mapper_res.joint_coef_mean, dtype=np.float64).reshape(-1)
    cov_raw_joint = np.asarray(mapper_res.joint_coef_cov, dtype=np.float64)

    pred = J @ coef_joint
    resid = eta_hat - pred
    dof = max(1, T - coef_joint.size)
    s_eta = max(float(np.std(eta_hat)), 1e-12)
    sigma2_delta_phys = float(np.sum(w_norm * resid**2) / dof)
    sigma2_delta_norm = max(sigma2_delta_phys / (s_eta**2), 1e-12)
    sigma_delta_norm = float(math.sqrt(sigma2_delta_norm))
    sigma_delta_phys = float(math.sqrt(max(sigma2_delta_phys, 0.0)))

    tau_int, n_eff, acf_lags = compute_autocorr_neff(np.sqrt(w_norm) * resid)
    cal_sigma2_eps = sigma2_delta_norm * (float(T) / n_eff)
    sd_scale_factor = float(math.sqrt(cal_sigma2_eps))

    # Recompute exact calibrated covariance via CoDyna's bayesian_linear_refit
    closure_dim = C_sel.shape[1]
    r_inner = m_inner.result
    n_prod_lib = len(r_inner.library.product_terms)
    n_lib_total = len(r_inner.library.names)
    selected_product_count = (
        int(np.sum(np.asarray(r_inner.selected_indices) >= n_lib_total - n_prod_lib))
        if n_prod_lib > 0
        else 0
    )
    regular_count = closure_dim - selected_product_count
    prior_prec = np.asarray(
        [1e-8] * known_dim
        + [1e-6] * regular_count
        + [m_inner.config.product_ridge] * selected_product_count,
        dtype=np.float64,
    )
    _, cov_cal_joint = bayesian_linear_refit(
        J,
        eta_hat,
        weights=w_eta,
        prior_precision=prior_prec,
        sigma2_eps=cal_sigma2_eps,
        normalize=True,
    )

    out: dict[str, Any] = {
        "support": "|".join(support),
        "sigma_delta_norm": sigma_delta_norm,
        "sigma_delta_phys": sigma_delta_phys,
        "tau_int": tau_int,
        "n_eff": n_eff,
        "acf_lags": acf_lags,
        "sd_scale_factor": sd_scale_factor,
        "coeffs": {},
    }
    for coeff, _truth, term_name in COEFFICIENTS:
        if term_name is None:
            mean_val = float(coef_joint[0])
            var_raw = float(cov_raw_joint[0, 0])
            var_cal = float(cov_cal_joint[0, 0])
            ok = np.isfinite(mean_val) and np.isfinite(var_raw) and var_raw >= 0.0 and np.isfinite(var_cal) and var_cal >= 0.0
        elif term_name in support:
            idx_s = support.index(term_name)
            j_idx = known_dim + idx_s
            mean_val = float(coef_joint[j_idx])
            var_raw = float(cov_raw_joint[j_idx, j_idx])
            var_cal = float(cov_cal_joint[j_idx, j_idx])
            ok = np.isfinite(mean_val) and np.isfinite(var_raw) and var_raw >= 0.0 and np.isfinite(var_cal) and var_cal >= 0.0
        else:
            out["coeffs"][coeff] = {"ok": False, "status": "missing_support"}
            continue
        out["coeffs"][coeff] = {
            "ok": bool(ok),
            "status": "ok" if ok else "invalid_posterior",
            "mean": mean_val,
            "var_raw": var_raw,
            "var_cal": var_cal,
        }
    return out


def _make_row(
    common: dict[str, Any],
    estimator: str,
    coeff: str,
    truth: float,
    mean: float,
    post_sd: float,
    within_sd: float,
    between_sd: float,
    sigma_delta_norm: float,
    sigma_delta_phys: float,
    tau_int: float,
    n_eff: float,
    sd_scale_factor: float,
    k_ok: int,
    status: str,
) -> dict[str, Any]:
    if status != "ok" or not np.isfinite(mean) or not np.isfinite(post_sd) or post_sd < 0.0:
        return dict(
            common,
            estimator=estimator,
            coefficient=coeff,
            truth=truth,
            mean=math.nan,
            posterior_sd=math.nan,
            within_sd=math.nan,
            between_sd=math.nan,
            sigma_delta_norm=sigma_delta_norm,
            sigma_delta_phys=sigma_delta_phys,
            tau_int=tau_int,
            n_eff=n_eff,
            sd_scale_factor=sd_scale_factor,
            lower_2sd=math.nan,
            upper_2sd=math.nan,
            within_2sd=False,
            z_score=math.nan,
            k_ok=k_ok,
            status=status,
        )
    lo = mean - 2.0 * post_sd
    hi = mean + 2.0 * post_sd
    within = abs(mean - truth) <= 2.0 * post_sd
    z_score = (mean - truth) / post_sd if post_sd > 0.0 else math.nan
    return dict(
        common,
        estimator=estimator,
        coefficient=coeff,
        truth=truth,
        mean=mean,
        posterior_sd=post_sd,
        within_sd=within_sd,
        between_sd=between_sd,
        sigma_delta_norm=sigma_delta_norm,
        sigma_delta_phys=sigma_delta_phys,
        tau_int=tau_int,
        n_eff=n_eff,
        sd_scale_factor=sd_scale_factor,
        lower_2sd=lo,
        upper_2sd=hi,
        within_2sd=within,
        z_score=z_score,
        k_ok=k_ok,
        status="ok",
    )


def _run_one_draw(task: tuple[str, int, int, int, str]) -> list[dict[str, Any]]:
    """Run one independent observation-noise draw + K smoother-draw refits."""
    repo_str, noise_seed, fit_seed, k_draws, plot_dir = task

    os.environ["JAX_ENABLE_X64"] = "1"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault(
        "XLA_FLAGS",
        "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    )
    os.environ["CODYNA_PROGNOSIS_PLOT_DIR"] = plot_dir

    repo = Path(repo_str).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    exp_dir = str(Path(__file__).resolve().parent)
    if exp_dir not in sys.path:
        sys.path.insert(0, exp_dir)

    from fresh_noise_coefficients import (
        PIPELINE_REL,
        compile_case_sections,
        enable_jax_x64,
    )
    from codyna.model.inferrer import PredictionResult
    import jax.numpy as jnp

    enable_jax_x64()
    source, load_case, fit_case = compile_case_sections(repo, "coulomb")
    assert source == repo / PIPELINE_REL / "dupont_unknown_mu.py"

    started = perf_counter()
    random.seed(fit_seed)
    np.random.seed(fit_seed)
    ns: dict[str, Any] = {
        "os": os,
        "sys": sys,
        "Path": Path,
        "seed": fit_seed,
        "__file__": str(source),
        "__name__": "__coverage_study_v2__",
    }
    common: dict[str, Any] = {
        "case": "coulomb",
        "seed": noise_seed,
        "fit_seed": fit_seed,
        "k_smoother_draws": k_draws,
        "error": "",
    }

    prev_cwd = Path.cwd()
    os.chdir(repo)
    rows: list[dict[str, Any]] = []
    try:
        exec(load_case, ns)
        clean_qddot = ns["x_true"][:, 2]
        generator_sd = float(0.05 * np.std(clean_qddot))
        noise = np.random.default_rng(noise_seed).normal(
            0.0, generator_sd, clean_qddot.size
        )
        ns["qddot_meas"] = clean_qddot + noise
        record_sd = float(np.std(noise))
        common["generator_sd"] = generator_sd
        common["record_sd"] = record_sd

        exec(fit_case, ns)

        losses = np.asarray(ns["losses_id"], dtype=float)
        if not np.all(np.isfinite(losses)):
            raise ValueError("nonfinite SVI loss")

        mapper_plain = ns["mapper_results"][0]
        result_id_4 = ns["result_id_4"]
        dupont_phi_fn = ns["dupont_phi_fn"]

        plain_cal_info = _calibrate_mapper_result(
            mapper_plain,
            np.asarray(result_id_4.mean[0], dtype=np.float64),
            np.asarray(result_id_4.cov[0], dtype=np.float64),
            dupont_phi_fn,
        )

        # Sample K trajectories from the smoother posterior (FFBS across K hyperparameter draws)
        ffbs_seed = 100000 + noise_seed * 100 + fit_seed
        z_draws, P_smooth_draws = _sample_smoother_trajectories_ffbs(
            dec_id=ns["dec_id"],
            y_meas_id=ns["y_meas_id"],
            param_samples_id=ns["param_samples_id"],
            x0_id=ns["x0_id"],
            P0_id=ns["P0_id"],
            dt=float(ns["dt"]),
            k_draws=k_draws,
            rng_seed=ffbs_seed,
        )

        # Refit CoDyna's MappingModel on each of the K sampled trajectories
        # Conditional on the model family selected by the unmodified plain fit
        # (so KAN fallback outliers on individual noisy FFBS draws do not
        # contaminate the fixed-law Rubin pool).
        mapper_id = ns["mapper_id"]
        mapper_id.show_progress = False
        if getattr(mapper_plain, "selected_model_kind", "") == "primitive":
            mapper_id.mapper_mode = "primitive"

        refit_infos: list[dict[str, Any]] = []
        for k in range(k_draws):
            pred_k = PredictionResult(
                mean=z_draws[k][None, :, :],
                samples=None,
                cov=P_smooth_draws[k][None, :, :, :],
            )
            m_k = mapper_id.fit_partitioned(
                pred_k,
                phi_fn=dupont_phi_fn,
                mu0=jnp.array([0.0], dtype=jnp.float64),
                phi_names=["dupont_friction_basis"],
            )[0]
            refit_infos.append(
                _calibrate_mapper_result(m_k, z_draws[k], P_smooth_draws[k], dupont_phi_fn)
            )

        elapsed = perf_counter() - started
        common["support"] = plain_cal_info["support"]
        common["loss_final"] = float(losses[-1])
        common["seconds"] = elapsed

        # Emit plain_raw and plain_cal rows
        for coeff, truth, _ in COEFFICIENTS:
            ci = plain_cal_info["coeffs"][coeff]
            if not ci["ok"]:
                for est in ("plain_raw", "plain_cal"):
                    rows.append(
                        _make_row(
                            common, est, coeff, truth,
                            math.nan, math.nan, math.nan, 0.0,
                            plain_cal_info["sigma_delta_norm"],
                            plain_cal_info["sigma_delta_phys"],
                            plain_cal_info["tau_int"],
                            plain_cal_info["n_eff"],
                            plain_cal_info["sd_scale_factor"],
                            1, ci["status"],
                        )
                    )
                continue
            sd_raw = float(math.sqrt(ci["var_raw"]))
            sd_cal = float(math.sqrt(ci["var_cal"]))
            rows.append(
                _make_row(
                    common, "plain_raw", coeff, truth,
                    ci["mean"], sd_raw, sd_raw, 0.0,
                    plain_cal_info["sigma_delta_norm"],
                    plain_cal_info["sigma_delta_phys"],
                    plain_cal_info["tau_int"],
                    plain_cal_info["n_eff"],
                    1.0,
                    1, "ok",
                )
            )
            rows.append(
                _make_row(
                    common, "plain_cal", coeff, truth,
                    ci["mean"], sd_cal, sd_cal, 0.0,
                    plain_cal_info["sigma_delta_norm"],
                    plain_cal_info["sigma_delta_phys"],
                    plain_cal_info["tau_int"],
                    plain_cal_info["n_eff"],
                    plain_cal_info["sd_scale_factor"],
                    1, "ok",
                )
            )

        # Emit pooled_raw and pooled_cal rows (Rubin's rule across K refits
        # that match the recovered physical support).
        valid_refits = [
            ri for ri in refit_infos
            if all(ri["coeffs"][c]["ok"] for c, _, _ in COEFFICIENTS)
        ]
        mean_sig_norm = (
            float(np.mean([ri["sigma_delta_norm"] for ri in valid_refits]))
            if valid_refits
            else math.nan
        )
        mean_sig_phys = (
            float(np.mean([ri["sigma_delta_phys"] for ri in valid_refits]))
            if valid_refits
            else math.nan
        )
        mean_tau = (
            float(np.mean([ri["tau_int"] for ri in valid_refits]))
            if valid_refits
            else math.nan
        )
        mean_neff = (
            float(np.mean([ri["n_eff"] for ri in valid_refits]))
            if valid_refits
            else math.nan
        )
        mean_scale = (
            float(np.mean([ri["sd_scale_factor"] for ri in valid_refits]))
            if valid_refits
            else math.nan
        )

        for coeff, truth, _ in COEFFICIENTS:
            ok_k = [ri["coeffs"][coeff] for ri in valid_refits]
            k_ok = len(ok_k)
            if k_ok < 2:
                for est in ("pooled_raw", "pooled_cal"):
                    rows.append(
                        _make_row(
                            common, est, coeff, truth,
                            math.nan, math.nan, math.nan, math.nan,
                            mean_sig_norm, mean_sig_phys, mean_tau, mean_neff, mean_scale,
                            k_ok, "insufficient_k_ok",
                        )
                    )
                continue

            means_k = np.array([c["mean"] for c in ok_k], dtype=np.float64)
            vars_raw_k = np.array([c["var_raw"] for c in ok_k], dtype=np.float64)
            vars_cal_k = np.array([c["var_cal"] for c in ok_k], dtype=np.float64)

            pooled_mean = float(np.mean(means_k))
            between_var = float(np.var(means_k, ddof=1))
            between_sd = float(math.sqrt(max(between_var, 0.0)))

            within_var_raw = float(np.mean(vars_raw_k))
            within_var_cal = float(np.mean(vars_cal_k))

            total_var_raw = within_var_raw + (1.0 + 1.0 / k_ok) * between_var
            total_var_cal = within_var_cal + (1.0 + 1.0 / k_ok) * between_var

            rows.append(
                _make_row(
                    common, "pooled_raw", coeff, truth,
                    pooled_mean,
                    float(math.sqrt(max(total_var_raw, 0.0))),
                    float(math.sqrt(max(within_var_raw, 0.0))),
                    between_sd,
                    mean_sig_norm, mean_sig_phys, mean_tau, mean_neff, 1.0,
                    k_ok, "ok",
                )
            )
            rows.append(
                _make_row(
                    common, "pooled_cal", coeff, truth,
                    pooled_mean,
                    float(math.sqrt(max(total_var_cal, 0.0))),
                    float(math.sqrt(max(within_var_cal, 0.0))),
                    between_sd,
                    mean_sig_norm, mean_sig_phys, mean_tau, mean_neff, mean_scale,
                    k_ok, "ok",
                )
            )
    except Exception as exc:
        elapsed = perf_counter() - started
        rows = [
            dict(
                common,
                estimator=est,
                coefficient=coeff,
                truth=truth,
                mean=math.nan,
                posterior_sd=math.nan,
                within_sd=math.nan,
                between_sd=math.nan,
                sigma_delta_norm=math.nan,
                sigma_delta_phys=math.nan,
                tau_int=math.nan,
                n_eff=math.nan,
                sd_scale_factor=math.nan,
                lower_2sd=math.nan,
                upper_2sd=math.nan,
                within_2sd=False,
                z_score=math.nan,
                k_ok=0,
                status="runtime_failure",
                support="",
                loss_final=math.nan,
                seconds=elapsed,
                error=repr(exc),
            )
            for est in ESTIMATORS
            for coeff, truth, _ in COEFFICIENTS
        ]
    finally:
        os.chdir(prev_cwd)

    def _fmt(est_name: str, coeff_name: str) -> str:
        r = next((x for x in rows if x["estimator"] == est_name and x["coefficient"] == coeff_name), None)
        if r is None:
            return "?"
        return f"{r['mean']:.4f}+/-{r['posterior_sd']:.4f}({int(bool(r['within_2sd']))})"

    print(
        f"[seed={noise_seed:02d}] {perf_counter() - started:.1f}s | "
        f"mu plain_raw={_fmt('plain_raw','mu')} plain_cal={_fmt('plain_cal','mu')} pooled_cal={_fmt('pooled_cal','mu')} | "
        f"B plain_cal={_fmt('plain_cal','B')} pooled_cal={_fmt('pooled_cal','B')}",
        flush=True,
    )
    return rows


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for est in ESTIMATORS:
        for coeff, truth, _ in COEFFICIENTS:
            c_rows = [
                r for r in rows
                if r["estimator"] == est and r["coefficient"] == coeff
            ]
            ok_rows = [r for r in c_rows if r["status"] == "ok"]
            n_draws = len(c_rows)
            n_ok = len(ok_rows)
            means = np.array([float(r["mean"]) for r in ok_rows], dtype=float)
            sds = np.array([float(r["posterior_sd"]) for r in ok_rows], dtype=float)
            w_sds = np.array([float(r["within_sd"]) for r in ok_rows], dtype=float)
            b_sds = np.array([float(r["between_sd"]) for r in ok_rows], dtype=float)
            sig_d = np.array([float(r["sigma_delta_norm"]) for r in ok_rows], dtype=float)
            taus = np.array([float(r["tau_int"]) for r in ok_rows], dtype=float)
            neffs = np.array([float(r["n_eff"]) for r in ok_rows], dtype=float)

            within_count = sum(1 for r in c_rows if bool(r["within_2sd"]))
            mean_of_means = float(np.mean(means)) if n_ok else math.nan
            bias = mean_of_means - truth if n_ok else math.nan
            rel_bias_pct = 100.0 * bias / truth if n_ok else math.nan
            empirical_sd = float(np.std(means, ddof=1)) if n_ok > 1 else math.nan
            mean_post_sd = float(np.mean(sds)) if n_ok else math.nan
            median_post_sd = float(np.median(sds)) if n_ok else math.nan
            ratio = (
                empirical_sd / mean_post_sd
                if (np.isfinite(empirical_sd) and np.isfinite(mean_post_sd) and mean_post_sd > 0.0)
                else math.nan
            )
            summaries.append(
                {
                    "case": "coulomb",
                    "estimator": est,
                    "coefficient": coeff,
                    "truth": truth,
                    "n_draws": n_draws,
                    "n_ok": n_ok,
                    "mean_of_means": mean_of_means,
                    "bias": bias,
                    "rel_bias_pct": rel_bias_pct,
                    "empirical_sd": empirical_sd,
                    "mean_posterior_sd": mean_post_sd,
                    "median_posterior_sd": median_post_sd,
                    "empirical_sd_over_reported_sd": ratio,
                    "within_2sd_count": within_count,
                    "within_2sd_rate": within_count / n_draws if n_draws else math.nan,
                    "mean_within_sd": float(np.mean(w_sds)) if n_ok else math.nan,
                    "mean_between_sd": float(np.mean(b_sds)) if n_ok else math.nan,
                    "mean_sigma_delta_norm": float(np.mean(sig_d)) if n_ok else math.nan,
                    "mean_tau_int": float(np.mean(taus)) if n_ok else math.nan,
                    "mean_n_eff": float(np.mean(neffs)) if n_ok else math.nan,
                }
            )
    return summaries


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--n-draws", type=int, default=30)
    parser.add_argument("--fit-seed", type=int, default=0)
    parser.add_argument("--k-smoother-draws", type=int, default=20)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    repo = args.repo.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    draws_csv = out_dir / "draws.csv"
    summary_csv = out_dir / "summary.csv"

    all_rows: list[dict[str, Any]] = []
    started_all = perf_counter()

    with tempfile.TemporaryDirectory(prefix="codyna_cov2_plots_") as plot_dir:
        tasks = [
            (str(repo), seed, args.fit_seed, args.k_smoother_draws, plot_dir)
            for seed in range(args.n_draws)
        ]
        workers = max(1, min(args.workers, args.n_draws))
        print(
            f"Starting Coulomb coverage study v2: N={args.n_draws} draws "
            f"(seeds 0..{args.n_draws - 1}), K={args.k_smoother_draws} FFBS smoother draws/refit, "
            f"workers={workers}, fit_seed={args.fit_seed}",
            flush=True,
        )
        if workers == 1:
            for task in tasks:
                all_rows.extend(_run_one_draw(task))
        else:
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=workers) as pool:
                for draw_rows in pool.imap_unordered(_run_one_draw, tasks):
                    all_rows.extend(draw_rows)

    est_order = {e: i for i, e in enumerate(ESTIMATORS)}
    coeff_order = {c: i for i, (c, _, _) in enumerate(COEFFICIENTS)}
    all_rows.sort(
        key=lambda r: (
            int(r["seed"]),
            est_order[r["estimator"]],
            coeff_order[r["coefficient"]],
        )
    )

    with draws_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=DRAW_COLUMNS)
        writer.writeheader()
        writer.writerows(all_rows)

    summary_rows = summarize(all_rows)
    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(
        f"\nCompleted {args.n_draws} draws (K={args.k_smoother_draws}) in {perf_counter() - started_all:.1f}s.",
        flush=True,
    )
    for s in summary_rows:
        print(
            f"{s['estimator']:10s} {s['coefficient']:2s} (truth={s['truth']}): "
            f"mean={s['mean_of_means']:.5f} (bias={s['bias']:+.5f}, {s['rel_bias_pct']:+.2f}%), "
            f"emp_sd={s['empirical_sd']:.5f}, post_sd={s['mean_posterior_sd']:.5f}, "
            f"emp/rep={s['empirical_sd_over_reported_sd']:.3f}, "
            f"2sd={s['within_2sd_count']}/{s['n_draws']} ({100.0 * s['within_2sd_rate']:.1f}%), "
            f"within={s['mean_within_sd']:.5f}, between={s['mean_between_sd']:.5f}, "
            f"sig_d={s['mean_sigma_delta_norm']:.4f}, n_eff={s['mean_n_eff']:.1f}",
            flush=True,
        )
    print(f"Saved:\n  {draws_csv}\n  {summary_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
