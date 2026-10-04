import pickle
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
from scipy import stats

from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.mapper import MappingModel


# Array Stitching Helpers
def _stitch_mean(mean_arr: np.ndarray) -> np.ndarray:
    """Converts (Partitions, Time, Dim) to (Time, Global_Dim)."""
    if mean_arr.ndim == 2:
        return mean_arr
    P, T, d = mean_arr.shape
    return mean_arr.transpose(1, 0, 2).reshape(T, P * d)


def _stitch_samples(samples_arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Converts (Samples, Partitions, Time, Dim) to (Samples, Time, Global_Dim)."""
    if samples_arr is None:
        return None
    if samples_arr.ndim == 3:
        return samples_arr
    S, P, T, d = samples_arr.shape
    return samples_arr.transpose(0, 2, 1, 3).reshape(S, T, P * d)


def _stitch_cov(cov_arr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Converts partitioned covariance back to a global block-diagonal covariance."""
    if cov_arr is None:
        return None
    if cov_arr.ndim in (2, 3):
        return cov_arr  # Already global (Time, Dim) or (Time, Dim, Dim)

    P, T, d, _ = cov_arr.shape
    global_cov = np.zeros((T, P * d, P * d))
    for i in range(P):
        start, end = i * d, (i + 1) * d
        global_cov[:, start:end, start:end] = cov_arr[i]
    return global_cov


def metrics(
    prediction: Any,
    true_states: np.ndarray,
    state_indices: Optional[List[int]] = None,
    nll_jitter: float = 1e-12,
    nll_jitter_fallback: float = 1e-4,
) -> Dict[str, float]:
    """
    State-vs-state metrics.

    Compares the predicted latent/state trajectory directly against true_states.

    Args:
        prediction:
            PredictionResult-like object with fields
            - mean: (Partitions, Time, Dim) or (Time, Dim)
            - cov:  (Partitions, Time, Dim, Dim) or (Time, Dim, Dim), optional
        true_states:
            Ground-truth state trajectory in STATE space, shape
            - (Time, Dim) or
            - (Partitions, Time, Dim)
        state_indices:
            Optional subset of state indices to evaluate.

    Returns:
        Dictionary with:
            rmse_state
            mae_state
            nll_state   (only if covariance is available)
    """
    results = {}

    # Stitch prediction into global state view
    x_pred = _stitch_mean(np.asarray(prediction.mean))  # (T, D)
    cov_pred = _stitch_cov(
        None if getattr(prediction, "cov", None) is None else np.asarray(prediction.cov)
    )  # (T, D, D) or None

    # Stitch truth if partitioned
    true_states = np.asarray(true_states)
    if true_states.ndim == 3:
        y_true = _stitch_mean(true_states)
    else:
        y_true = true_states

    # Align lengths safely
    T = min(x_pred.shape[0], y_true.shape[0])
    x_pred = x_pred[:T]
    y_true = y_true[:T]
    if cov_pred is not None:
        cov_pred = cov_pred[:T]

    # Select dimensions
    if state_indices is None:
        idx = np.arange(x_pred.shape[1])
    else:
        idx = np.asarray(state_indices)

    x_sel = x_pred[:, idx]
    y_sel = y_true[:, idx]

    # RMSE / MAE in state space
    err = x_sel - y_sel
    raw_rmse = float(np.sqrt(np.mean(err**2)))
    raw_mae = float(np.mean(np.abs(err)))

    # Normalised RMSE — divide by std of true signal per dimension, then average
    std_per_dim = np.std(y_sel, axis=0)  # (D,)
    std_per_dim = np.where(std_per_dim < 1e-12, 1.0, std_per_dim)  # guard flat signals
    rmse_per_dim = np.sqrt(np.mean(err**2, axis=0))  # (D,)
    nrmse_per_dim = rmse_per_dim / std_per_dim  # (D,)

    results["rmse_state"] = raw_rmse
    results["mae_state"] = raw_mae
    results["nrmse_state"] = float(np.mean(nrmse_per_dim))  # scalar summary
    results["nrmse_per_dim"] = nrmse_per_dim.tolist()  # per-state breakdown

    # Gaussian NLL in state space
    # Uses prediction.cov directly, no decoder.H / decoder.R.
    if cov_pred is not None:
        nll_accum = 0.0
        D = len(idx)

        for t in range(T):
            mu_t = x_pred[t, idx]
            yt = y_true[t, idx]
            resid = yt - mu_t

            Sigma_t = cov_pred[t][np.ix_(idx, idx)]
            Sigma_t = 0.5 * (Sigma_t + Sigma_t.T)  # symmetry
            Sigma_t = Sigma_t + nll_jitter * np.eye(D)

            sign, logdet = np.linalg.slogdet(Sigma_t)
            if sign <= 0:
                Sigma_t = Sigma_t + nll_jitter_fallback * np.eye(D)
                sign, logdet = np.linalg.slogdet(Sigma_t)

            if sign <= 0 or not np.isfinite(logdet):
                print(
                    f"  [metrics] WARNING: Sigma_t not PD at t={t} after fallback jitter — skipping timestep NLL."
                )
                continue

            try:
                quad = resid @ np.linalg.solve(Sigma_t, resid)
            except np.linalg.LinAlgError:
                print(
                    f"  [metrics] WARNING: singular Sigma_t at t={t} — skipping timestep NLL."
                )
                continue

            nll_accum += 0.5 * (logdet + quad + D * np.log(2.0 * np.pi))

        results["nll_state"] = float(nll_accum / (T * D))

    return results


def aggregate_runs(metric_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """
    Aggregate metrics from multiple runs.

    Args:
        metric_dicts:
            List of dictionaries returned by metrics(...)

    Returns:
        {
            metric_name: {
                "mean": ...,
                "std": ...,
                "runs": [...]
            }
        }
    """
    if len(metric_dicts) == 0:
        raise ValueError("metric_dicts is empty")

    # union of keys that appear in all runs — skip list-valued metrics (e.g. nrmse_per_dim)
    common_keys = set(metric_dicts[0].keys())
    for d in metric_dicts[1:]:
        common_keys &= set(d.keys())
    common_keys = sorted(
        k for k in common_keys if not isinstance(metric_dicts[0][k], list)
    )

    agg = {}
    for k in common_keys:
        vals = np.array([d[k] for d in metric_dicts], dtype=float)
        agg[k] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "runs": vals.tolist(),
        }

    # Pretty print
    n = len(metric_dicts)
    col_w = 12
    header = f"{'Metric':<16}" + "".join(
        f"{('Run ' + str(i + 1)):>{col_w}}" for i in range(n)
    )
    header += f"{'Mean':>{col_w}}{'Std':>{col_w}}"
    print(header)
    print("-" * len(header))

    for k in common_keys:
        vals = agg[k]["runs"]
        row = f"{k:<16}" + "".join(f"{v:>{col_w}.4f}" for v in vals)
        row += f"{agg[k]['mean']:>{col_w}.4f}{agg[k]['std']:>{col_w}.4f}"
        print(row)

    return agg


def plot_heatmaps(
    prediction: Any,
    # ── ODE (non-spatial) mode ───────────────────────────────────────────────
    dt: float = None,
    solution_indices: List[int] = None,
    latent_indices: Optional[List[int]] = None,
    true_solution: Optional[np.ndarray] = None,
    latent_truth_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    # ── Spatial PDE mode  (prediction.mean shape = (N_x, N_t, D)) ───────────
    # Pass x_vec to activate spatial mode.
    x_vec: Optional[np.ndarray] = None,  # (N_x,) spatial grid
    t_vec: Optional[np.ndarray] = None,  # (N_t,) time grid
    true_fields: Optional[List[np.ndarray]] = None,  # one (N_x, N_t) per row
    row_titles: Optional[List[str]] = None,  # label for each row
    train_idx: Optional[int] = None,  # vertical train/test split line
    title: Optional[str] = None,
    # ── Shared ───────────────────────────────────────────────────────────────
    save_fig_as: Optional[str] = None,
):
    """
    Spatio-Temporal Heatmaps.

    Spatial mode (x_vec provided):
        prediction.mean shape  : (N_x, N_t, D)
        prediction.cov  shape  : (N_x, N_t, D, D)
        solution_indices       : state dims to plot as rows
        true_fields            : list of (N_x, N_t) ground-truth arrays, one per row
        Layout per row         : True | Predicted | Posterior std | Error (true - pred)

    ODE mode (x_vec=None, dt provided):
        Legacy behaviour — stitches partitions and plots vs time step.
    """
    # ── Spatial mode ─────────────────────────────────────────────────────────
    if x_vec is not None:
        mean_np = np.array(prediction.mean)  # (N_x, N_t, D)
        cov_np = (
            np.array(prediction.cov)
            if getattr(prediction, "cov", None) is not None
            else None
        )

        n_rows = len(solution_indices)
        t_ax = t_vec if t_vec is not None else np.arange(mean_np.shape[1])
        extent = [t_ax[0], t_ax[-1], x_vec[0], x_vec[-1]]
        kw_base = dict(aspect="auto", origin="lower", extent=extent)

        col_headers = ["True", "Predicted", "Posterior std", "Error (true \u2212 pred)"]
        fig, axes = plt.subplots(
            n_rows,
            4,
            figsize=(20, 4.5 * n_rows),
            sharex=True,
            sharey=True,
        )
        if n_rows == 1:
            axes = axes[None, :]  # ensure 2-D indexing

        if title:
            fig.suptitle(title, fontsize=13)

        for row, idx in enumerate(solution_indices):
            pred_field = mean_np[:, :, idx]  # (N_x, N_t)
            true_field = true_fields[row] if true_fields is not None else None
            row_label = row_titles[row] if row_titles is not None else f"state {idx}"

            # posterior std
            if cov_np is not None:
                std_field = np.sqrt(np.maximum(cov_np[:, :, idx, idx], 0.0))
            else:
                std_field = np.zeros_like(pred_field)

            error_field = (
                (true_field - pred_field)
                if true_field is not None
                else np.zeros_like(pred_field)
            )

            kw_sig = dict(**kw_base, cmap="Spectral")

            # col 0 — true (autoscale)
            if true_field is not None:
                im0 = axes[row, 0].imshow(true_field, **kw_sig)
            else:
                im0 = axes[row, 0].imshow(np.zeros_like(pred_field), **kw_sig)
            plt.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.04)

            # col 1 — predicted (autoscale)
            im1 = axes[row, 1].imshow(pred_field, **kw_sig)
            plt.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.04)

            # col 2 — posterior std
            im2 = axes[row, 2].imshow(std_field, **kw_base, cmap="inferno")
            plt.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.04)

            # col 3 — error
            err_max = np.abs(error_field).max() or 1.0
            im3 = axes[row, 3].imshow(
                error_field, **kw_base, cmap="berlin", vmin=-err_max, vmax=err_max
            )
            plt.colorbar(im3, ax=axes[row, 3], fraction=0.046, pad=0.04)

            # train/test split line + axis labels
            for col, (ax, header) in enumerate(zip(axes[row], col_headers)):
                if train_idx is not None:
                    ax.axvline(
                        t_ax[train_idx], color="white", lw=1.5, ls="--", alpha=0.8
                    )
                ax.set_ylabel(f"{row_label}\nx")
                ax.set_xlabel("t")
                if row == 0:
                    ax.set_title(header, fontsize=11)

        plt.tight_layout()
        if save_fig_as:
            plt.savefig(save_fig_as, dpi=300, bbox_inches="tight")
        plt.show()
        return

    # ── ODE (legacy) mode ────────────────────────────────────────────────────
    x_full = _stitch_mean(prediction.mean)
    total_len = x_full.shape[0]

    cov_full = _stitch_cov(prediction.cov)
    if cov_full is not None:
        if cov_full.ndim == 3:
            std_full = np.sqrt(np.diagonal(cov_full, axis1=1, axis2=2))
        else:
            std_full = np.sqrt(cov_full)
    else:
        std_full = np.zeros_like(x_full)

    sol_pred = x_full[:, solution_indices].T
    sol_std = std_full[:, solution_indices].T
    extent = [0, total_len * dt, sol_pred.shape[0], 0]

    has_latent = latent_indices is not None and len(latent_indices) > 0
    n_rows = 2 if has_latent else 1

    fig, axes = plt.subplots(
        n_rows, 4, figsize=(24, 5 * n_rows), sharex=True, sharey=True
    )
    if n_rows == 1:
        axes = [axes]

    sol_max = np.abs(sol_pred).max()
    im = axes[0][1].imshow(
        sol_pred,
        aspect="auto",
        cmap="Spectral",
        vmin=-sol_max,
        vmax=sol_max,
        extent=extent,
    )
    plt.colorbar(im, ax=axes[0][1])
    axes[0][1].set_title(r"Predicted $u(x,t)$")

    im = axes[0][2].imshow(sol_std, aspect="auto", cmap="inferno", extent=extent)
    plt.colorbar(im, ax=axes[0][2])
    axes[0][2].set_title(r"Uncertainty $\sigma_u$")

    if has_latent:
        lat_pred = x_full[:, latent_indices].T
        lat_std = std_full[:, latent_indices].T
        im = axes[1][1].imshow(lat_pred, aspect="auto", cmap="Spectral", extent=extent)
        plt.colorbar(im, ax=axes[1][1])
        axes[1][1].set_title(r"Predicted $\eta(x,t)$")

    plt.tight_layout()
    if save_fig_as:
        plt.savefig(save_fig_as, dpi=300)
    plt.show()


def plot_posterior(
    prediction: Any,
    true_states: Optional[np.ndarray] = None,
    plot_indices: Optional[List[int]] = None,
    conf: float = 0.95,
    title: str = "Posterior State Bands",
    subplot_titles: Optional[List[str]] = None,
    save_fig_as: Optional[str] = None,
):
    """
    Plots continuous trajectory bands using ensemble spread or filter covariance.
    """
    # Stitch arrays to global view to avoid 3-value unpacking ValueError
    mean_arr = _stitch_mean(prediction.mean)
    total_len, state_dim = mean_arr.shape
    time_steps = np.arange(total_len)

    cov_arr = _stitch_cov(prediction.cov)
    samples_arr = _stitch_samples(prediction.samples)

    # Total predictive variance by the law of total variance:
    #   Var(x_t | y) = E_θ[P_t(θ)]  +  Var_θ(m_t(θ))
    #                    ^^^                  ^^^
    #               avg KF cov          spread of per-sample means
    #           (state uncertainty)    (parameter uncertainty)
    # prediction.cov already contains this sum (computed in infer()).
    if cov_arr is not None:
        if cov_arr.ndim == 3:
            std = np.sqrt(np.maximum(np.diagonal(cov_arr, axis1=1, axis2=2), 1e-12))
        else:
            std = np.sqrt(np.maximum(cov_arr, 1e-12))
        z = stats.norm.ppf((1 + conf) / 2)
        lo, hi = mean_arr - z * std, mean_arr + z * std
    # Fallback: ensemble quantiles (parameter uncertainty only, no KF covariance)
    elif samples_arr is not None:
        q = (1.0 - conf) / 2.0
        lo = np.quantile(samples_arr, q, axis=0)
        hi = np.quantile(samples_arr, 1.0 - q, axis=0)
    else:
        lo = hi = mean_arr

    dims = plot_indices if plot_indices else list(range(state_dim))
    fig, axes = plt.subplots(len(dims), 1, figsize=(12, 3 * len(dims)), sharex=True)
    if len(dims) == 1:
        axes = [axes]

    for i, d in enumerate(dims):
        ax = axes[i]
        ax.fill_between(
            time_steps,
            lo[:, d],
            hi[:, d],
            alpha=0.4,
            linewidth=0,
            color=(5 / 255, 157 / 255, 245 / 255),
            label=f"{int(conf * 100)}% CI",
        )
        ax.plot(time_steps, mean_arr[:, d], color="red", label="Median")

        if true_states is not None:
            ax.plot(
                time_steps[: true_states.shape[0]],
                true_states[:, d],
                "k--",
                label="True",
            )

        label = subplot_titles[i] if subplot_titles else f"State {d}"
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)

    axes[0].legend(loc="upper right")
    plt.xlabel("Time Step")
    plt.suptitle(title)
    plt.tight_layout()
    if save_fig_as:
        plt.savefig(save_fig_as)
    plt.show()


def plot_mapper_posterior(
    mapper_result: Any,  # MapperResult
    X_state: np.ndarray,  # The state trajectory to evaluate on, e.g., (Time, State_Dim)
    true_eta: Optional[np.ndarray] = None,  # Ground truth latent force (Time,)
    conf: float = 0.95,
    title: str = "Mapping for Latent Force",
    save_fig_as: Optional[str] = None,
):
    """
    Plots the predicted latent force from the Bayesian Sparse Regression mapper.
    """
    # Squeeze partition dimension if passed as (1, Time, Dim)
    if X_state.ndim == 3 and X_state.shape[0] == 1:
        X_state = X_state[0]

    # Generate predictions using the discovered algebraic equation
    eta_mean, eta_var = mapper_result.predict(X_state)

    # Calculate uncertainty bands (epistemic uncertainty from coefficient covariance)
    std = np.sqrt(np.maximum(eta_var, 1e-12))
    z = stats.norm.ppf((1 + conf) / 2)
    lo = eta_mean - z * std
    hi = eta_mean + z * std

    time_steps = np.arange(len(eta_mean))

    plt.figure(figsize=(12, 4))
    plt.fill_between(
        time_steps,
        lo,
        hi,
        alpha=0.4,
        color=(5 / 255, 157 / 255, 245 / 255),
        label=f"Mapper {int(conf * 100)}% CI",
    )
    plt.plot(time_steps, eta_mean, color="red", lw=2, label="Mapper Mean")

    if true_eta is not None:
        # Squeeze partition dimension if needed
        if true_eta.ndim == 2 and true_eta.shape[0] == 1:
            true_eta = true_eta[0]
        elif true_eta.ndim == 3 and true_eta.shape[0] == 1:
            true_eta = true_eta[0, :, 0]

        plt.plot(
            time_steps[: len(true_eta)], true_eta, "k--", lw=1.5, label=r"True $\eta$"
        )

    # Format the discovered equation for the title
    equation_parts = []
    for w, n in zip(mapper_result.active_weights, mapper_result.active_names):
        equation_parts.append(f"{w:.2f}*{n}")
    equation_str = (
        " + ".join(equation_parts) if equation_parts else "0 (All terms eliminated)"
    )

    plt.title(f"{title}\n" + r"$\eta \approx $" + f"{equation_str}")
    plt.xlabel("Time Step")
    plt.ylabel(r"Latent Force $\eta$")
    plt.legend(loc="upper right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_fig_as:
        plt.savefig(save_fig_as)
    plt.show()


# ==============================================================================
# Full GP-SDE + HBSR Pipeline
# ==============================================================================


def run_pipeline(
    # --- Library ---
    regularities: List[int],
    dt: float,
    # --- Identification ---
    H_id: np.ndarray,  # observation matrix               (D_obs, D_state)
    R_id: np.ndarray,  # measurement noise covariance     (D_obs, D_obs)
    y_id_train: np.ndarray,  # training observations            (T_train, D_obs)
    y_id_full: np.ndarray,  # full sequence for smoother       (T_full, D_obs)
    # --- Mapper specs ---
    # One tuple per latent force: (state_indices, eta_index, degree)
    #   state_indices — which state columns are polynomial features
    #   eta_index     — which state column is the latent to learn
    #   degree        — polynomial degree for the library
    mapper_specs: List[Tuple[List[int], int, int]],
    # --- Prognosis ---
    H_prog: np.ndarray,  # prognosis observation matrix     (D_obs_p, D_state)
    R_prog: np.ndarray,  # prognosis measurement noise      (D_obs_p, D_obs_p)
    y_prog: np.ndarray,  # prognosis observations           (T_prog, D_obs_p)
    eta_obs_channels: List[int],  # rows of y_prog/R the mapper injects into
    component_type: str = "matern",
    # --- Initial conditions (optional) ---
    x0_id: Optional[np.ndarray] = None,
    P0_id: Optional[np.ndarray] = None,
    x0_prog: Optional[np.ndarray] = None,
    P0_prog: Optional[np.ndarray] = None,
    # --- Per-stage kwargs ---
    train_id_kwargs: Optional[Dict] = None,  # iterations, learning_rate, etc.
    train_prog_kwargs: Optional[Dict] = None,
    infer_id_kwargs: Optional[Dict] = None,  # n_samples, smooth, etc.
    infer_prog_kwargs: Optional[Dict] = None,
    model_id_kwargs: Optional[Dict] = None,  # InferenceModel priors, rank, etc.
    model_prog_kwargs: Optional[Dict] = None,
) -> Dict:
    """
    End-to-end GP-SDE + Heteroskedastic Bayesian Sparse Regression pipeline.

    Stages:
        1. Build identification model (KF + library + decoder + InferenceModel)
        2. Train on y_id_train
        3. Run smoother on y_id_full  ->  smoother_result
        4. Fit one HBSR mapper per entry in mapper_specs  ->  mapper_results
        5. Combine mappers into a single Kalman injection fn
        6. Build prognosis model with injection fn
        7. Train on y_prog
        8. Run filter on y_prog  ->  prog_result

    Returns dict with keys:
        smoother_result       — PredictionResult (identification, smoothed)
        mapper_results        — List[MapperResult], one per mapper_spec
        posterior_params_id   — raw SVI posterior samples (identification)
        losses_id             — ELBO loss curve (identification)
        prog_result           — PredictionResult (prognosis, filtered)
        posterior_params_prog — raw SVI posterior samples (prognosis)
        losses_prog           — ELBO loss curve (prognosis)
    """
    # Lazy imports to avoid circular dependencies at module load time
    _train_id = train_id_kwargs or {}
    _train_prog = train_prog_kwargs or {}
    _infer_id = infer_id_kwargs or {}
    _infer_prog = infer_prog_kwargs or {}
    _model_id = model_id_kwargs or {}
    _model_prog = model_prog_kwargs or {}

    # Add partition dimension (Partitions=1) to all array inputs
    def _p(arr):
        return jnp.array(arr, dtype=jnp.float64)[None, ...] if arr is not None else None

    y_train_p = _p(y_id_train)
    y_full_p = _p(y_id_full)
    y_prog_p = _p(y_prog)
    x0_id_p = _p(x0_id)
    P0_id_p = _p(P0_id)
    x0_prog_p = _p(x0_prog)
    P0_prog_p = _p(P0_prog)

    H_id_j = jnp.array(H_id, dtype=jnp.float64)
    R_id_j = jnp.array(R_id, dtype=jnp.float64)
    H_prog_j = jnp.array(H_prog, dtype=jnp.float64)
    R_prog_j = jnp.array(R_prog, dtype=jnp.float64)

    # ── 1 & 2. Identification: build + train ──────────────────────────────────
    print("[ 1/4 ] Training identification model...")
    lib_id = ComponentLibrary.from_regularities(
        regularities=regularities,
        dt=dt,
        component_type=component_type,
    )
    kf_id = SquareRootKalmanFilterSmoother()
    dec_id = Decoder(kf=kf_id, library=lib_id, H=H_id_j, R=R_id_j)
    mdl_id = InferenceModel(decoder=dec_id, **_model_id)

    posterior_params_id, losses_id = mdl_id.train(
        observations=y_train_p,
        x0=x0_id_p,
        P0=P0_id_p,
        **_train_id,
    )

    # ── 3. Identification: smoother ───────────────────────────────────────────
    print("[ 2/4 ] Running smoother...")
    smoother_result = mdl_id.infer(
        observations=y_full_p,
        posterior_params=posterior_params_id,
        x0=x0_id_p,
        P0=P0_id_p,
        **{"smooth": True, **_infer_id},
    )

    # ── 4. HBSR mapper fitting ────────────────────────────────────────────────
    print("[ 3/4 ] Fitting HBSR mappers...")
    mapper_results = []
    for state_indices, eta_index, degree in mapper_specs:
        mapper = MappingModel(
            state_indices=state_indices,
            eta_index=eta_index,
            degree=degree,
        )
        result = mapper.fit(smoother_result, per_partition=False)[0]
        mapper_results.append(result)
        print(f"        Latent {eta_index} — active terms: {result.active_names}")

    # ── 5. Build combined injection fn ────────────────────────────────────────
    inject_fn = MappingModel.combine_injection_fns(
        results=mapper_results,
        eta_obs_channels=eta_obs_channels,
        R_base=R_prog_j,
    )

    # ── 6 & 7. Prognosis: build + train ──────────────────────────────────────
    print("[ 4/4 ] Training prognosis model...")
    lib_prog = ComponentLibrary.from_regularities(
        regularities=regularities,
        dt=dt,
        component_type=component_type,
    )
    kf_prog = SquareRootKalmanFilterSmoother(measurement_injection_fn=inject_fn)
    dec_prog = Decoder(kf=kf_prog, library=lib_prog, H=H_prog_j, R=R_prog_j)
    mdl_prog = InferenceModel(decoder=dec_prog, **_model_prog)

    posterior_params_prog, losses_prog = mdl_prog.train(
        observations=y_prog_p,
        x0=x0_prog_p,
        P0=P0_prog_p,
        **_train_prog,
    )

    # ── 8. Prognosis: infer ───────────────────────────────────────────────────
    _infer_prog.setdefault("smooth", False)
    prog_result = mdl_prog.infer(
        observations=y_prog_p,
        posterior_params=posterior_params_prog,
        x0=x0_prog_p,
        P0=P0_prog_p,
        **_infer_prog,
    )

    print("Pipeline complete.")
    return {
        "smoother_result": smoother_result,
        "mapper_results": mapper_results,
        "posterior_params_id": posterior_params_id,
        "losses_id": np.array(losses_id),
        "prog_result": prog_result,
        "posterior_params_prog": posterior_params_prog,
        "losses_prog": np.array(losses_prog),
    }
