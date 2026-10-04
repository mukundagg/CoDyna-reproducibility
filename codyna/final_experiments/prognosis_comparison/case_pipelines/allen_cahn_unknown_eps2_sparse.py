from __future__ import annotations
import os
from pathlib import Path

CODYNA_ROOT = Path(__file__).resolve().parents[3]
seed = int(globals().get("seed", os.environ.get("CODYNA_PROGNOSIS_SEED", "0")))
try:
    from IPython.display import display
except ImportError:
    display = print


import os
import sys
from pathlib import Path

REPO_ROOT = Path.cwd().resolve()
for candidate in (REPO_ROOT, *REPO_ROOT.parents):
    if (candidate / "pyproject.toml").exists() and (candidate / "codyna").is_dir():
        REPO_ROOT = candidate
        break
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd
import jax.numpy as jnp
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

from codyna.estimators.spatial_kalman import SpatialKalmanFilterSmoother
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.mapper import MappingModel

print("jax x64:", jax.config.read("jax_enable_x64"))


EXPERIMENT_DIR = REPO_ROOT / "codyna" / "experiments"
CSV_PATH = EXPERIMENT_DIR / "datasets" / "allen_cahn_data.csv"
FIG_DIR = Path(
    os.environ.get(
        "CODYNA_PROGNOSIS_PLOT_DIR",
        "final_experiments/prognosis_comparison/results/plots",
    )
)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)

N_x = int(df["x_idx"].max()) + 1
N_t = int(df["t_idx"].max()) + 1
x_vec = np.sort(df["x"].unique())
t_vec = np.sort(df["t"].unique())
dt = float(t_vec[1] - t_vec[0])
dx = float(x_vec[1] - x_vec[0])
train_idx = int(0.8 * N_t)

EPS2 = 1e-4
DOMAIN = float(dx * N_x)
k_ang = 2.0 * np.pi * np.fft.fftfreq(N_x, d=DOMAIN / N_x)
k_ang_jax = jnp.array(k_ang, dtype=jnp.float64)


def field(col):
    return df[col].to_numpy().reshape(N_x, N_t)


id_u = field("id_u")
id_eta = field("id_eta")
prog_u = field("prog_u")
prog_eta = field("prog_eta")
prog_f = field("prog_f")

measurement_noise_sigma = 0.05 * float(np.sqrt(np.mean(id_u**2)))
id_u_meas = field("id_u_meas")

N_OBS = 150
rng_sparse = np.random.default_rng(42)
obs_idx = np.sort(rng_sparse.choice(N_x, N_OBS, replace=False))
x_obs = x_vec[obs_idx]
id_u_sparse = id_u[obs_idx, :]  # clean scoring truth
id_u_meas_sparse = id_u_meas[obs_idx, :]
id_eta_sparse = id_eta[obs_idx, :]
id_u_observed = np.full_like(id_u, np.nan)
id_u_observed[obs_idx, :] = id_u_meas_sparse

eta_check_id = np.sqrt(np.mean((id_eta - 5.0 * id_u**3) ** 2))
eta_check_prog = np.sqrt(np.mean((prog_eta - 5.0 * prog_u**3) ** 2))

print(f"Dataset: {CSV_PATH}")
print(f"Grid: N_x={N_x}, N_t={N_t}, dx={dx:.5f}, dt={dt:.5f}, train_idx={train_idx}")
print(f"eta=5u^3 checks | ID RMSE={eta_check_id:.3e}, PROG RMSE={eta_check_prog:.3e}")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def spectral_xx_np(u_field):
    u_hat = np.fft.fft(u_field, axis=0)
    return np.real(np.fft.ifft(-(k_ang[:, None] ** 2) * u_hat, axis=0))


def spectral_xx_jax(u_vec):
    u_hat = jnp.fft.fft(u_vec)
    return jnp.real(jnp.fft.ifft(-(k_ang_jax**2) * u_hat))


def sensor_spline_xx_np(u_field):
    """Second derivative reconstructed only from the 150 sensor values."""
    u_field = np.asarray(u_field, dtype=np.float64)
    out = np.empty_like(u_field)
    for k in range(u_field.shape[1]):
        out[:, k] = CubicSpline(x_obs, u_field[:, k]).derivative(2)(x_obs)
    return out


def heatmap(ax, field, title, cmap="Spectral", vmin=None, vmax=None):
    im = ax.imshow(
        field,
        aspect="auto",
        origin="lower",
        extent=[t_vec[0], t_vec[-1], x_vec[0], x_vec[-1]],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("t")
    ax.set_ylabel("x")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def _limits(truth, pred):
    lo = float(min(np.nanmin(truth), np.nanmin(pred)))
    hi = float(max(np.nanmax(truth), np.nanmax(pred)))
    if lo == hi:
        lo, hi = lo - 1.0, hi + 1.0
    return lo, hi


def plot_spatial_panels(
    truths, preds, stds, names, title, train_idx=None, save_path=None
):
    fig, axes = plt.subplots(
        len(names),
        4,
        figsize=(20, 4.2 * len(names)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.suptitle(title, fontsize=13)
    for row, (truth, pred, std, name) in enumerate(zip(truths, preds, stds, names)):
        err = truth - pred
        vmin, vmax = _limits(truth, pred)
        heatmap(
            axes[row, 0], truth, f"True\n{name}", cmap="Spectral", vmin=vmin, vmax=vmax
        )
        heatmap(
            axes[row, 1],
            pred,
            f"Predicted\n{name}",
            cmap="Spectral",
            vmin=vmin,
            vmax=vmax,
        )
        heatmap(
            axes[row, 2],
            std,
            f"Posterior std\n{name}",
            cmap="inferno",
            vmin=0.0,
            vmax=float(np.nanmax(std)) or 1.0,
        )
        emax = float(np.nanmax(np.abs(err))) or 1.0
        heatmap(
            axes[row, 3],
            err,
            f"Error (true - pred)\n{name}",
            cmap="coolwarm",
            vmin=-emax,
            vmax=emax,
        )
        for ax in axes[row]:
            if train_idx is not None:
                ax.axvline(t_vec[train_idx], color="white", lw=1.5, ls="--", alpha=0.85)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


y_meas = np.stack([id_u_meas_sparse, np.zeros_like(id_u_meas_sparse)], axis=-1).astype(
    np.float64
)
y_train = jnp.array(y_meas[:, :train_idx, :], dtype=jnp.float64)

H = jnp.array(
    [
        [1.0, 0.0, 0.0],
        [-5.0, 1.0, 1.0],
    ],
    dtype=jnp.float64,
)

R = jnp.diag(jnp.array([measurement_noise_sigma**2, 1e-11], dtype=jnp.float64))

x0 = jnp.array(
    np.stack([id_u_meas_sparse[:, 0], np.zeros(N_OBS), np.zeros(N_OBS)], axis=1)[
        :, :, None
    ],
    dtype=jnp.float64,
)
P0 = jnp.tile(jnp.eye(3, dtype=jnp.float64)[None] * 1e-6, (N_OBS, 1, 1))

kf = SpatialKalmanFilterSmoother()  # no injection fn -- eps2 unknown
lib = ComponentLibrary.from_regularities(regularities=[1, 0], dt=dt)
dec = Decoder(kf=kf, library=lib, H=H, R=R)
mdl = InferenceModel(decoder=dec, spatial=True, rng_seed=seed)

print("State: [u, u_dot, eta_total]  where eta_total = 5u^3 - eps2*u_xx")
print("PDE constraint: -5u + u_dot + eta_total = 0  (y[1]=0, no eps2 injected)")
print(f"Identification sites: {N_OBS} sensor locations; prognosis grid: {N_x}")
print("R diag:", np.diag(np.array(R)))


param_samples, losses = mdl.train(
    observations=y_train,
    x0=x0,
    P0=P0,
    iterations=500,
    learning_rate=1e-2,
    clip_norm=5.0,
    posterior_samples=120,
)

plt.figure(figsize=(7, 3))
plt.plot(losses)
plt.xlabel("iteration")
plt.ylabel("ELBO loss")
plt.title("Allen-Cahn identification training loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("median lambdas:", np.array(jnp.median(param_samples["lambda_samples"], axis=0)))
print("median sigmas :", np.array(jnp.median(param_samples["sigma_samples"], axis=0)))


result_id = mdl.infer(
    observations=jnp.array(y_meas, dtype=jnp.float64),
    posterior_params=param_samples,
    x0=x0,
    P0=P0,
    smooth=True,
    n_samples=30,
)

mean_id = np.array(result_id.mean)
cov_id = np.array(result_id.cov)
u_id_pred = mean_id[:, :, 0]
udot_id_pred = mean_id[:, :, 1]
eta_id_pred = mean_id[:, :, 2]  # eta_total = 5u^3 - eps2*u_xx
u_xx_id_pred = sensor_spline_xx_np(u_id_pred)

std_u_id = np.sqrt(np.maximum(cov_id[:, :, 0, 0], 0.0))
std_eta_id = np.sqrt(np.maximum(cov_id[:, :, 2, 2], 0.0))

u_xx_true_full = spectral_xx_np(id_u)
u_xx_true_sparse = u_xx_true_full[obs_idx, :]
eta_total_true = id_eta_sparse - EPS2 * u_xx_true_sparse

plot_spatial_panels(
    truths=[id_u_sparse, eta_total_true],
    preds=[u_id_pred, eta_id_pred],
    stds=[std_u_id, std_eta_id],
    names=[r"$u(x,t)$", r"$\eta_{total}(x,t)=5u^3 - \epsilon^2 u_{xx}$"],
    title="Allen-Cahn Unknown EPS2 -- Identification Smoother",
    train_idx=train_idx,
    save_path=FIG_DIR / "allen_cahn_unk_identification_results.png",
)

print(f"ID RMSE u          : {rmse(u_id_pred, id_u_sparse):.5f}")
print(f"ID RMSE eta_total  : {rmse(eta_id_pred, eta_total_true):.5f}")


class _ResultView:
    def __init__(self, result, t_start, t_end):
        self.mean = np.array(result.mean)[:, t_start:t_end, :]
        self.cov = np.array(result.cov)[:, t_start:t_end, :, :]


def phi_minus_uxx(mean):
    """Known basis: -u_xx.  eta_total = EPS2 * (-u_xx) + 5u^3, so learned mu = EPS2."""
    u_field = mean[:, :, 0]  # [N_OBS, T]
    return (-sensor_spline_xx_np(u_field))[:, :, None]  # [N_OBS, T, 1]


mapper = MappingModel(
    state_indices=[0],
    eta_index=2,
    min_degree=2,
    degree=3,
    use_kernel_basis=False,
    k_target=1,
    epochs=4000,
    lr_lam=5e-3,
    lam_init=5e-2,
    warmup_epochs=800,
    dual_update_every=25,
    eval_threshold=0.49,
    prior_sigma0=50.0,
    mapper_mode="primitive",
    show_progress=False,
    seed=42,
)
result_view = _ResultView(result_id, 5, train_idx)
mapper_results = mapper.fit_partitioned(
    result_view,
    phi_fn=phi_minus_uxx,
    mu0=jnp.array([0.0], dtype=jnp.float64),
    phi_names=["minus_u_xx"],
)
mapper_result = mapper_results[0]

EPS2_learned = float(np.asarray(mapper_result.known_mu).reshape(-1)[0])
EPS2_learned_std = float(
    np.sqrt(np.asarray(mapper_result.known_Sigma).reshape(1, 1)[0, 0])
)

print(f"Learned EPS2 : {EPS2_learned:.6e} +/- {EPS2_learned_std:.6e}")
print(f"True EPS2    : {EPS2:.6e}")
print(f"Abs error    : {abs(EPS2_learned - EPS2):.6e}")
print("Residual active terms:", mapper_result.active_names)
print("Residual weights     :", mapper_result.active_weights)

eta_cubic_flat, eta_cubic_var_flat = mapper_result.predict(mean_id.reshape(-1, 3))
eta_cubic = eta_cubic_flat.reshape(N_OBS, N_t)
eta_cubic_std = np.sqrt(np.maximum(eta_cubic_var_flat.reshape(N_OBS, N_t), 0.0))

eta_total_recon = eta_cubic - EPS2_learned * u_xx_id_pred

resid_id = udot_id_pred - (EPS2_learned * u_xx_id_pred + 5.0 * u_id_pred - eta_cubic)
print(f"ID residual RMS PDE  : {np.sqrt(np.mean(resid_id**2)):.5e}")

plot_spatial_panels(
    truths=[eta_total_true, id_eta_sparse],
    preds=[eta_total_recon, eta_cubic],
    stds=[np.zeros_like(eta_cubic_std), eta_cubic_std],
    names=[
        r"$\eta_{total}$ (true vs reconstructed)",
        r"$\eta_{cubic}=5u^3$ (true vs mapper residual)",
    ],
    title="Allen-Cahn Unknown EPS2 -- Partitioned Mapper",
    train_idx=train_idx,
    save_path=FIG_DIR / "allen_cahn_unk_mapper_results.png",
)

eta_true_tr = id_eta_sparse[:, :train_idx].ravel()
eta_true_te = id_eta_sparse[:, train_idx:].ravel()
eta_cubic_tr = eta_cubic[:, :train_idx].ravel()
eta_cubic_te = eta_cubic[:, train_idx:].ravel()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle(r"Partitioned Mapper -- Allen-Cahn unknown $\epsilon^2$", fontsize=13)
lim = float(max(np.max(np.abs(id_eta_sparse)), np.max(np.abs(eta_cubic))))
lims = [-lim, lim]
kw_tr = dict(s=0.5, alpha=0.3, rasterized=True, color="steelblue", label="Train")
kw_te = dict(s=0.5, alpha=0.3, rasterized=True, color="darkorange", label="Test")
for ax, ytr, yte, title in [
    (
        axes[0],
        eta_id_pred[:, :train_idx].ravel(),
        eta_id_pred[:, train_idx:].ravel(),
        r"Identified $\eta_{total}$ vs True $\eta=5u^3$",
    ),
    (axes[1], eta_cubic_tr, eta_cubic_te, r"Mapper residual vs True $\eta=5u^3$"),
]:
    ax.scatter(eta_true_tr, ytr, **kw_tr)
    ax.scatter(eta_true_te, yte, **kw_te)
    ax.plot(lims, lims, "r--", lw=1.5, label="y = x")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"True $\eta = 5u^3$")
    ax.set_ylabel(r"Predicted")
    ax.set_title(title)
    ax.legend(markerscale=6)
    ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "allen_cahn_unk_mapper_scatter.png", dpi=300, bbox_inches="tight")
plt.show()

print(
    f"Mapper cubic RMSE train: {rmse(eta_cubic[:, :train_idx], id_eta_sparse[:, :train_idx]):.5f}"
)
print(
    f"Mapper cubic RMSE test : {rmse(eta_cubic[:, train_idx:], id_eta_sparse[:, train_idx:]):.5f}"
)
