from __future__ import annotations
import os
from pathlib import Path

CODYNA_ROOT = Path(__file__).resolve().parents[3]
seed = int(globals().get("seed", os.environ.get("CODYNA_PROGNOSIS_SEED", "0")))
try:
    from IPython.display import display
except ImportError:
    display = print


import jax
import numpy as np
import pandas as pd
import jax.numpy as jnp
import matplotlib.pyplot as plt

jax.config.update("jax_enable_x64", True)


CSV_PATH = CODYNA_ROOT / "experiments" / "datasets" / "allen_cahn_data.csv"
df = pd.read_csv(CSV_PATH)

N_x, N_t = 512, 201
EPS2 = 1e-4

t_vec = np.sort(df["t"].unique())  # (N_t,)
x_vec = np.sort(df["x"].unique())  # (N_x,)
dt = float(t_vec[1] - t_vec[0])  # 0.005
dx = float(x_vec[1] - x_vec[0])  # 2/512

train_frac = 0.8
train_idx = int(train_frac * N_t)  # 160


def field(col):
    return df[col].to_numpy().reshape(N_x, N_t)


u_id = field("id_u")  # (N_x, N_t)  true solution
eta_id = field("id_eta")  # (N_x, N_t)  5*u^3
prog_u = field("prog_u")
prog_eta = field("prog_eta")
prog_f = field("prog_f")

measurement_noise_sigma = 0.05 * float(np.sqrt(np.mean(u_id**2)))
u_id_meas = field("id_u_meas")

DOMAIN = 2.0  # x in [-1, 1)
_k_ang = (
    2.0 * np.pi * np.fft.fftfreq(N_x, d=DOMAIN / N_x)
)  # (N_x,) — captured in closure

print(f"Dataset : {CSV_PATH}")
print(f"Grid    : N_x={N_x}, N_t={N_t}, dx={dx:.5f}, dt={dt}")
print(f"Train   : t in [0, {t_vec[train_idx - 1]:.3f}]  ({train_idx} steps)")
print(f"Full    : t in [0, {t_vec[-1]:.3f}]  ({N_t} steps)")


N_OBS = 150
rng_sparse = np.random.default_rng(42)
obs_idx = np.sort(rng_sparse.choice(N_x, N_OBS, replace=False))  # (150,)
x_obs = x_vec[obs_idx]  # (150,)  spatial coords
u_true_sparse = u_id[obs_idx, :]  # (150, N_t), clean scoring truth
u_obs_sparse = u_id_meas[obs_idx, :]  # (150, N_t), noisy measurements
eta_obs_sparse = eta_id[obs_idx, :]  # (150, N_t)  for metrics only
u_id_observed = np.full_like(u_id, np.nan)
u_id_observed[obs_idx, :] = u_id_meas[obs_idx, :]
print(f"Sparse  : N_OBS={N_OBS}, obs_idx range [{obs_idx[0]}, {obs_idx[-1]}]")


from codyna.estimators.periodic_fourier_operator import fit_periodic_second_derivative

_period = float(x_vec[-1] - x_vec[0] + dx)
_dxx_fit = fit_periodic_second_derivative(
    x_obs, u_obs_sparse[:, :train_idx], period=_period
)
u_xx_sparse = _dxx_fit.left_factor @ (_dxx_fit.right_factor @ u_obs_sparse)
print(f"u_xx_sparse shape: {u_xx_sparse.shape}")
print(
    f"Fourier-GCV dxx: modes={_dxx_fit.modes}, "
    f"lambda={_dxx_fit.regularization:.6g}, df={_dxx_fit.effective_df:.3f}"
)


from codyna.estimators.spatial_kalman import (
    SpatialKalmanFilterSmoother,
    factorized_linear_stitched_moments,
    fit_physics_variance_scale,
    fit_squared_exponential_length_scale,
    linear_stitched_moments,
    squared_exponential_stencil_error,
)
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.mapper import MappingModel
from codyna.utils import plot_heatmaps


y_meas = np.stack([u_obs_sparse, np.zeros_like(u_obs_sparse)], axis=-1).astype(
    np.float64
)
y_train = jnp.array(y_meas[:, :train_idx, :])  # (N_OBS, train_idx, 2)
print(f"y_train.shape = {y_train.shape}")  # expect (150, 160, 2)

H = jnp.array(
    [
        [1.0, 0.0, 0.0],  # y[0] = u
        [-5.0, 1.0, 1.0],  # y[1] = u_dot + eta  (PDE balance)
    ],
    dtype=jnp.float64,
)

sigma_u = measurement_noise_sigma
sigma_resid = 1e-6
R = jnp.diag(
    jnp.array(
        [
            sigma_u**2,
            10 * sigma_resid**2,
        ],
        dtype=jnp.float64,
    )
)

_k_ang_jax = jnp.array(
    _k_ang, dtype=jnp.float64
)  # (512,) — kept for Cell 6 / prognosis
_EPS2 = float(EPS2)
_R = R

_physics_left = jnp.asarray(EPS2 * _dxx_fit.left_factor, dtype=jnp.float64)
_physics_right = jnp.asarray(_dxx_fit.right_factor, dtype=jnp.float64)
_operator_error = jnp.asarray(EPS2**2 * _dxx_fit.variance, dtype=jnp.float64)
_gamma2 = 1.0


def spatial_injection_fn(y_all_t, x_pred_all, P_pred_all, t):
    physics_mean, physics_variance = factorized_linear_stitched_moments(
        x_pred_all[:, 0, 0],
        P_pred_all[:, 0, 0],
        _physics_left,
        _physics_right,
    )
    y_out = y_all_t.at[:, 1].set(physics_mean)
    R_eff = (
        jnp.broadcast_to(_R, (N_OBS, 2, 2))
        .at[:, 1, 1]
        .add(_gamma2 * _operator_error + physics_variance)
    )
    return y_out, R_eff


x0 = jnp.array(
    np.stack([u_obs_sparse[:, 0], np.zeros(N_OBS), np.zeros(N_OBS)], axis=1)[:, :, None]
)  # (N_OBS, 3, 1)
P0 = jnp.tile(jnp.eye(3, dtype=jnp.float64)[None] * 1e-6, (N_OBS, 1, 1))

kf = SpatialKalmanFilterSmoother(spatial_injection_fn=spatial_injection_fn)
lib = ComponentLibrary.from_regularities(regularities=[1, 0], dt=dt)
dec = Decoder(kf=kf, library=lib, H=H, R=R)
mdl = InferenceModel(rng_seed=seed, decoder=dec, spatial=True)

print(f"State dim    : 3  [u, u_dot, eta]")
print(f"Architecture : SpatialKalmanFilterSmoother  (scan outer, vmap inner)")
print(f"Identification sites: {N_OBS} sensor locations; prognosis grid: {N_x}")
print(f"H[1]         : [-5, 1, 1]  ->  observes u_dot + eta (PDE balance)")


param_samples, losses = mdl.train(
    observations=y_train,  # (N_OBS, train_idx, 2)
    x0=x0,  # (N_OBS, 3, 1)
    P0=P0,  # (N_OBS, 3, 3)
    iterations=500,
    learning_rate=1e-2,
    clip_norm=5.0,
)

plt.figure(figsize=(8, 3))
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("ELBO loss")
plt.title("SVI training loss -- Identification")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

lambda_med = jnp.median(param_samples["lambda_samples"], axis=0)
sigma_med = jnp.median(param_samples["sigma_samples"], axis=0)
print("Learned GP hyperparameters:")
for i, lbl in enumerate(["u", "eta"]):
    print(
        f"  l_{lbl:<5} = {float(lambda_med[i]):.4f}    s_{lbl:<5} = {float(sigma_med[i]):.4f}"
    )


result = mdl.infer(
    observations=jnp.array(y_meas),  # (N_OBS, N_t, 2)
    posterior_params=param_samples,
    x0=x0,
    P0=P0,
    smooth=True,
)

mean = np.array(result.mean)  # (N_OBS, N_t, 3)
u_pred = mean[:, :, 0]
eta_pred = mean[:, :, 2]

plot_heatmaps(
    result,
    x_vec=x_obs,
    t_vec=t_vec,
    solution_indices=[0, 2],
    true_fields=[u_true_sparse, eta_obs_sparse],
    row_titles=[r"$u(x,t)$", r"$\eta(x,t)$"],
    train_idx=train_idx,
    title=(
        "Allen-Cahn Identification -- GP-SDE Smoother\n"
        r"$u_t = \varepsilon^2 u_{xx} + 5u - \eta$,   $\eta = 5u^3$"
    ),
)

rmse_u_tr = np.sqrt(
    np.mean((u_pred[:, :train_idx] - u_true_sparse[:, :train_idx]) ** 2)
)
rmse_u_te = np.sqrt(
    np.mean((u_pred[:, train_idx:] - u_true_sparse[:, train_idx:]) ** 2)
)
rmse_eta_tr = np.sqrt(
    np.mean((eta_pred[:, :train_idx] - eta_obs_sparse[:, :train_idx]) ** 2)
)
rmse_eta_te = np.sqrt(
    np.mean((eta_pred[:, train_idx:] - eta_obs_sparse[:, train_idx:]) ** 2)
)

print(f"          {'Train':>10}  {'Test':>10}")
print(f"RMSE  u : {rmse_u_tr:>10.4f}  {rmse_u_te:>10.4f}")
print(f"RMSE eta: {rmse_eta_tr:>10.4f}  {rmse_eta_te:>10.4f}")


_k2 = _k_ang_jax[:, None] ** 2  # (512, 1)

u_id_hat = jnp.fft.fft(jnp.array(u_id, dtype=jnp.float64), axis=0)  # (512, N_t)
u_xx_true_full = np.array(jnp.real(jnp.fft.ifft(-_k2 * u_id_hat, axis=0)))  # (512, N_t)
u_xx_true_sparse = u_xx_true_full[obs_idx, :]  # (150, N_t)

diff = u_xx_sparse - u_xx_true_sparse  # Fourier-GCV vs spectral truth

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
extent = [t_vec[0], t_vec[-1], 0, N_OBS]
kw = dict(aspect="auto", origin="lower", extent=extent, cmap="RdBu_r")

vmax = max(float(np.abs(u_xx_true_sparse).max()), float(np.abs(u_xx_sparse).max()))
im0 = axes[0].imshow(u_xx_true_sparse, vmin=-vmax, vmax=vmax, **kw)
im1 = axes[1].imshow(u_xx_sparse, vmin=-vmax, vmax=vmax, **kw)
dmax = float(np.abs(diff).max())
im2 = axes[2].imshow(diff, vmin=-dmax, vmax=dmax, **kw)

titles = [
    r"True $u_{xx}$ (spectral, sliced to obs locs)",
    r"Fourier-GCV $u_{xx}$ (150 sparse obs)",
    r"Difference  spline $-$ spectral_true",
]
for ax, im, title in zip(axes, [im0, im1, im2], titles):
    ax.set_title(title)
    ax.set_xlabel("t")
    ax.set_ylabel("obs index")
    fig.colorbar(im, ax=ax, shrink=0.85)

plt.suptitle(r"Fourier-GCV $u_{xx}$ vs spectral truth  (150 sparse obs)")
plt.tight_layout()
plt.show()

rmse = float(np.sqrt(np.mean(diff**2)))
mae = float(np.mean(np.abs(diff)))
maxae = float(np.abs(diff).max())
print(f"u_xx difference  (Fourier-GCV - spectral_true):")
print(f"  RMSE : {rmse:.6e}")
print(f"  MAE  : {mae:.6e}")
print(f"  Max  : {maxae:.6e}")


class _ResultView:
    """Lightweight view of smoother result restricted to a time slice."""

    def __init__(self, result, t_end):
        self.mean = np.array(result.mean)[:, 5:t_end, :]  # (N_x, T', 3)
        self.cov = np.array(result.cov)[:, 5:t_end, :, :]  # (N_x, T', 3, 3)


mapper = MappingModel(
    state_indices=[0],
    eta_index=2,
    min_degree=2,
    degree=3,
    k_target=1,
    use_kernel_basis=False,
    epochs=4000,
    mapper_mode="primitive",
    show_progress=False,
    seed=42,
)
mapper_result = mapper.fit(_ResultView(result, train_idx), per_partition=False)[0]

print("Mapper discovered terms:")
print("  Active terms :", mapper_result.active_names)
print("  Weights      :", mapper_result.active_weights)
print("  Variances    :", mapper_result.active_variances)

mean_full = np.array(result.mean)  # (N_x, N_t, 3)
eta_smooth_2d = mean_full[:, :, 2]  # (N_x, N_t)
eta_map_flat, _ = mapper_result.predict(mean_full.reshape(-1, 3))
eta_map_2d = eta_map_flat.reshape(N_OBS, N_t)

eta_sm_tr = eta_smooth_2d[:, :train_idx].ravel()
eta_sm_te = eta_smooth_2d[:, train_idx:].ravel()
eta_mp_tr = eta_map_2d[:, :train_idx].ravel()
eta_mp_te = eta_map_2d[:, train_idx:].ravel()
eta_true_tr = eta_obs_sparse[:, :train_idx].ravel()
eta_true_te = eta_obs_sparse[:, train_idx:].ravel()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(r"Bayesian Sparse Regression -- Allen-Cahn  $\eta = 5u^3$", fontsize=13)

lim = [-5.1, 5.1]
kw_tr = dict(s=0.5, alpha=0.3, rasterized=True, color="steelblue", label="Train")
kw_te = dict(s=0.5, alpha=0.3, rasterized=True, color="darkorange", label="Test")

for ax, (ytr, yte), title in [
    (axes[0], (eta_sm_tr, eta_sm_te), "Smoother vs True"),
    (axes[1], (eta_mp_tr, eta_mp_te), "Mapper vs True"),
]:
    ax.scatter(eta_true_tr, ytr, **kw_tr)
    ax.scatter(eta_true_te, yte, **kw_te)
    ax.plot(lim, lim, "r--", lw=1.5, label="y = x")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel(r"True $\eta$")
    ax.set_ylabel(r"Predicted $\hat{\eta}$")
    ax.set_title(title)
    ax.legend(markerscale=6)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

rmse_sm_tr = np.sqrt(
    np.mean((eta_smooth_2d[:, :train_idx] - eta_obs_sparse[:, :train_idx]) ** 2)
)
rmse_sm_te = np.sqrt(
    np.mean((eta_smooth_2d[:, train_idx:] - eta_obs_sparse[:, train_idx:]) ** 2)
)
rmse_mp_tr = np.sqrt(
    np.mean((eta_map_2d[:, :train_idx] - eta_obs_sparse[:, :train_idx]) ** 2)
)
rmse_mp_te = np.sqrt(
    np.mean((eta_map_2d[:, train_idx:] - eta_obs_sparse[:, train_idx:]) ** 2)
)

print(f"\n          {'Train':>10}  {'Test':>10}")
print(f"Smoother: {rmse_sm_tr:>10.4f}  {rmse_sm_te:>10.4f}")
print(f"Mapper  : {rmse_mp_tr:>10.4f}  {rmse_mp_te:>10.4f}")
