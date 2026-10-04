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
import subprocess
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")


def _has_nvidia_gpu():
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        return result.returncode == 0 and "GPU" in result.stdout
    except FileNotFoundError:
        return False


_IN_COLAB = "google.colab" in sys.modules or Path("/content").exists()
_HAS_GPU = _has_nvidia_gpu()
if _HAS_GPU:
    os.environ["JAX_PLATFORMS"] = "cuda"
else:
    os.environ.pop("JAX_PLATFORMS", None)

if _IN_COLAB and _HAS_GPU:
    repo_dir = Path("/content/codyna")
    if not repo_dir.exists():
        git_token = globals().get("GIT_TOKEN") or os.environ.get("GIT_TOKEN") or ""
        clone_url = "https://github.com/mukundagg/CoDyna.git"
        if git_token:
            clone_url = f"https://{git_token}@github.com/mukundagg/CoDyna.git"
        subprocess.run(["rm", "-rf", "/content/CoDyna", "/content/codyna"], check=True)
        subprocess.run(["git", "clone", clone_url, "/content/codyna"], check=True)

    requirements_candidates = [
        repo_dir / "requirements.txt",
        repo_dir / "codyna" / "requirements.txt",
    ]
    requirements = next(
        (path for path in requirements_candidates if path.exists()), None
    )
    loose_nojax = repo_dir / "requirements_loose_nojax.txt"

    subprocess.run([sys.executable, "-m", "pip", "cache", "purge"], check=False)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "uninstall",
            "-y",
            "jax",
            "jaxlib",
            "jax-cuda12-plugin",
            "jax-cuda12-pjrt",
            "jax-cuda13-plugin",
            "jax-cuda13-pjrt",
        ],
        check=False,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "numpy==2.0.2",
            "scipy==1.16.3",
        ],
        check=True,
    )

    if requirements is not None:
        with requirements.open() as src, loose_nojax.open("w") as dst:
            for line in src:
                raw = line.strip()
                if (
                    not raw
                    or raw.startswith("#")
                    or raw.startswith("-e")
                    or "/Users/" in raw
                ):
                    continue
                pkg = raw.split("==", 1)[0].split(">=", 1)[0].split("<=", 1)[0].strip()
                if pkg.lower().startswith(
                    ("jax", "jaxlib", "jax-cuda", "nvidia-", "numpy", "scipy")
                ):
                    continue
                dst.write(pkg + "\n")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", str(loose_nojax)], check=True
        )
    else:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "numpyro",
                "optax",
                "optuna",
                "scikit-learn",
                "pandas",
                "matplotlib",
                "tqdm",
                "scienceplots",
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-cache-dir",
            "numpy==2.0.2",
            "scipy==1.16.3",
            "jax[cuda13]",
        ],
        check=True,
    )
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
elif _IN_COLAB:
    print(
        "Colab GPU not detected; skipped clone/install. Select a GPU runtime before running prognosis cells."
    )
else:
    print("Local runtime detected; using existing workspace environment.")


import os
import sys
from pathlib import Path


def _find_repo_root():
    candidates = []
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    candidates.extend(
        [
            Path("/content/CoDyna"),
            Path("/content/CoDyna/codyna"),
            Path.home() / "CoDyna",
            Path.home() / "work" / "CoDyna",
        ]
    )
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.name == "codyna" and (candidate / "model").is_dir():
            return candidate.parent
        if (candidate / "codyna" / "model").is_dir():
            return candidate
        if (candidate / "pyproject.toml").exists() and (candidate / "codyna").is_dir():
            return candidate
    raise ModuleNotFoundError(
        "Could not locate the CoDyna repo root. Run the first Colab bootstrap cell "
        "or cd to the cloned CoDyna repository before importing codyna."
    )


REPO_ROOT = _find_repo_root()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault("JAX_ENABLE_X64", "1")


def _ensure_codyna_runtime_deps():
    import importlib.util
    import subprocess

    required = {
        "numpyro": "numpyro",
        "optax": "optax",
        "optuna": "optuna",
        "sklearn": "scikit-learn",
        "tqdm": "tqdm",
    }
    missing = [
        pkg
        for module, pkg in required.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        print("Installing missing CoDyna runtime dependencies:", missing)
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True)


_ensure_codyna_runtime_deps()

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
import pandas as pd
import jax.numpy as jnp
import matplotlib.pyplot as plt

from codyna.estimators.spatial_kalman import (
    SpatialKalmanFilterSmoother,
    burgers_local_product_moments,
    fit_physics_variance_scale,
    fit_squared_exponential_length_scale,
    linear_stitched_moments,
    local_unscented_moments,
    squared_exponential_stencil_error,
    uncertainty_contribution_summary,
)
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.mapper import (
    MappingModel,
    apply_scalar_mapper_refit,
    refit_burgers_mapper_coefficient,
)

print("jax x64:", jax.config.read("jax_enable_x64"))


EXPERIMENT_DIR = REPO_ROOT / "codyna" / "experiments"
CSV_PATH = EXPERIMENT_DIR / "datasets" / "inviscid_burgers_data.csv"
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
train_idx = int(0.75 * N_t)
DOMAIN = float(dx * N_x)


def field(col):
    return df[col].to_numpy().reshape(N_x, N_t)


id_u = field("id_u")
id_u_meas = field("id_u_meas")
id_ux = field("id_u_x")
id_eta = field("id_eta_flux") if "id_eta_flux" in df.columns else field("id_eta")
prog_u = field("prog_u")
prog_ux = (
    field("prog_u_x_tvd_smooth")
    if "prog_u_x_tvd_smooth" in df.columns
    else field("prog_u_x")
)
prog_eta = (
    field("prog_eta_flux") if "prog_eta_flux" in df.columns else field("prog_eta")
)
prog_f = field("prog_f") if "prog_f" in df.columns else np.zeros_like(prog_u)

k_ang = 2.0 * np.pi * np.fft.fftfreq(N_x, d=DOMAIN / N_x)
k_ang_jax = jnp.array(k_ang, dtype=jnp.float64)

print(f"Dataset: {CSV_PATH}")
print(f"Grid: N_x={N_x}, N_t={N_t}, dx={dx:.5f}, dt={dt:.5f}, train_idx={train_idx}")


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


def central_dx_np(u_field):
    return (np.roll(u_field, -1, axis=0) - np.roll(u_field, 1, axis=0)) / (2.0 * dx)


def central_dx_jax(u_field):
    return (jnp.roll(u_field, -1, axis=0) - jnp.roll(u_field, 1, axis=0)) / (2.0 * dx)


ORACLE_TRUE_FLUX_COEFFICIENT = 1.0  # oracle/true-coefficient ablation only


def rusanov_flux_div_np(u_vec, theta):
    u_r = np.roll(u_vec, -1)
    flux = 0.5 * theta * u_vec**2
    flux_r = 0.5 * theta * u_r**2
    a = np.maximum(np.abs(theta * u_vec), np.abs(theta * u_r))
    flux_half = 0.5 * (flux + flux_r) - 0.5 * a * (u_r - u_vec)
    return (flux_half - np.roll(flux_half, 1)) / dx


def rusanov_ux_np(u_vec, eps=5e-2):
    eta_flux = rusanov_flux_div_np(u_vec, ORACLE_TRUE_FLUX_COEFFICIENT)
    sign = np.where(u_vec >= 0.0, 1.0, -1.0)
    u_safe = np.where(np.abs(u_vec) > eps, u_vec, sign * eps)
    return eta_flux / u_safe


def rusanov_flux_div_jax(u_vec, theta):
    u_r = jnp.roll(u_vec, -1)
    flux = 0.5 * theta * u_vec**2
    flux_r = 0.5 * theta * u_r**2
    a = jnp.maximum(jnp.abs(theta * u_vec), jnp.abs(theta * u_r))
    flux_half = 0.5 * (flux + flux_r) - 0.5 * a * (u_r - u_vec)
    return (flux_half - jnp.roll(flux_half, 1)) / dx


def rusanov_ux_jax(u_vec, eps=5e-2):
    eta_flux = rusanov_flux_div_jax(u_vec, ORACLE_TRUE_FLUX_COEFFICIENT)
    sign = jnp.where(u_vec >= 0.0, 1.0, -1.0)
    u_safe = jnp.where(jnp.abs(u_vec) > eps, u_vec, sign * eps)
    return eta_flux / u_safe


def godunov_flux_np(u_left, u_right):
    f_left = 0.5 * u_left**2
    f_right = 0.5 * u_right**2
    rarefaction = u_left <= u_right
    rare_flux = np.where(u_left >= 0.0, f_left, np.where(u_right <= 0.0, f_right, 0.0))
    shock_speed = 0.5 * (u_left + u_right)
    shock_flux = np.where(shock_speed >= 0.0, f_left, f_right)
    return np.where(rarefaction, rare_flux, shock_flux)


def godunov_flux_div_np(u_vec):
    flux_half = godunov_flux_np(u_vec, np.roll(u_vec, -1))
    return (flux_half - np.roll(flux_half, 1)) / dx


def godunov_ux_np(u_vec, eps=5e-2):
    eta_flux = godunov_flux_div_np(u_vec)
    sign = np.where(u_vec >= 0.0, 1.0, -1.0)
    u_safe = np.where(np.abs(u_vec) > eps, u_vec, sign * eps)
    return eta_flux / u_safe


def godunov_flux_jax(u_left, u_right):
    f_left = 0.5 * u_left**2
    f_right = 0.5 * u_right**2
    rarefaction = u_left <= u_right
    rare_flux = jnp.where(
        u_left >= 0.0, f_left, jnp.where(u_right <= 0.0, f_right, 0.0)
    )
    shock_speed = 0.5 * (u_left + u_right)
    shock_flux = jnp.where(shock_speed >= 0.0, f_left, f_right)
    return jnp.where(rarefaction, rare_flux, shock_flux)


def godunov_flux_div_jax(u_vec):
    flux_half = godunov_flux_jax(u_vec, jnp.roll(u_vec, -1))
    return (flux_half - jnp.roll(flux_half, 1)) / dx


def godunov_ux_jax(u_vec, eps=5e-2):
    eta_flux = godunov_flux_div_jax(u_vec)
    sign = jnp.where(u_vec >= 0.0, 1.0, -1.0)
    u_safe = jnp.where(jnp.abs(u_vec) > eps, u_vec, sign * eps)
    return eta_flux / u_safe


def _signal_limits(truth, pred, name):
    if name.startswith("$u("):
        return float(min(np.nanmin(truth), np.nanmin(pred))), float(
            max(np.nanmax(truth), np.nanmax(pred))
        )
    combined_abs = np.abs(np.concatenate([np.ravel(truth), np.ravel(pred)]))
    vmax = float(np.nanpercentile(combined_abs, 99.5))
    vmax = max(vmax, 1e-12)
    return -vmax, vmax


def plot_spatial_panels(
    truths, preds, stds, names, title, train_idx=None, save_path=None
):
    fig, axes = plt.subplots(
        len(names),
        4,
        figsize=(20, 4.5 * len(names)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    fig.suptitle(title, fontsize=13)
    headers = ["True", "Predicted", "Posterior std", "Error (true - pred)"]
    for row, (truth, pred, std, name) in enumerate(zip(truths, preds, stds, names)):
        err = truth - pred
        vmin, vmax = _signal_limits(truth, pred, name)
        heatmap(
            axes[row, 0],
            truth,
            f"{headers[0]}\n{name}",
            cmap="Spectral",
            vmin=vmin,
            vmax=vmax,
        )
        heatmap(
            axes[row, 1],
            pred,
            f"{headers[1]}\n{name}",
            cmap="Spectral",
            vmin=vmin,
            vmax=vmax,
        )
        heatmap(
            axes[row, 2],
            std,
            f"{headers[2]}\n{name}",
            cmap="inferno",
            vmin=0.0,
            vmax=float(np.nanmax(std)) or 1.0,
        )
        emax = float(np.nanpercentile(np.abs(err), 99.5)) or 1.0
        heatmap(
            axes[row, 3],
            err,
            f"{headers[3]}\n{name}",
            cmap="berlin",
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


def eta_product_std(u, ux, cov):
    var_u = cov[:, :, 0, 0]
    var_ux = cov[:, :, 2, 2]
    cov_u_ux = cov[:, :, 0, 2]
    var_eta = ux**2 * var_u + u**2 * var_ux + 2.0 * u * ux * cov_u_ux
    return np.sqrt(np.maximum(var_eta, 0.0))


H_id = jnp.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ],
    dtype=jnp.float64,
)

y_meas = np.stack(
    [id_u_meas, np.zeros_like(id_u), np.zeros_like(id_u)], axis=-1
).astype(np.float64)
y_train = jnp.array(y_meas[:, :train_idx, :], dtype=jnp.float64)

_R_u, _R_pde, _R_ux_base = 1e-8, 5e-5, 1e-8
R = jnp.diag(jnp.array([_R_u, _R_pde, _R_ux_base], dtype=jnp.float64))

_stencil_indices = jnp.stack(
    [jnp.roll(jnp.arange(N_x), 1), jnp.arange(N_x), jnp.roll(jnp.arange(N_x), -1)],
    axis=1,
)
_ux_weights = jnp.tile(
    jnp.array([-0.5 / dx, 0.0, 0.5 / dx], dtype=jnp.float64), (N_x, 1)
)
UX_INJECTION_MODE = "blend50central"


def _tvd_ux_uniform_np(u_field):
    dl = (u_field - np.roll(u_field, 1, axis=0)) / dx
    dr = (np.roll(u_field, -1, axis=0) - u_field) / dx
    return np.where(
        dl * dr > 0.0, np.sign(dl) * np.minimum(np.abs(dl), np.abs(dr)), 0.0
    )


def _ux_injection_uniform_np(u_field):
    return 0.5 * _tvd_ux_uniform_np(u_field) + 0.5 * central_dx_np(u_field)


_ux_injection_observed = _ux_injection_uniform_np(id_u_meas)
_ux_scale = jnp.asarray(
    float(np.percentile(np.abs(_ux_injection_observed), 95)) + 1e-8, dtype=jnp.float64
)


def _local_ux(values):
    dl = (values[1] - values[0]) / dx
    dr = (values[2] - values[1]) / dx
    tvd = jnp.where(
        dl * dr > 0.0, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0
    )
    central = (values[2] - values[0]) / (2.0 * dx)
    return 0.5 * tvd + 0.5 * central


_kernel_length_scale = fit_squared_exponential_length_scale(
    x_vec, id_u_meas[:, :train_idx], periodic_length=N_x * dx
)
_operator_error = squared_exponential_stencil_error(
    _ux_weights, jnp.tile(jnp.array([-dx, 0.0, dx]), (N_x, 1)), _kernel_length_scale, 1
)


def make_spatial_injection_fn(gamma2):
    gamma2 = jnp.asarray(gamma2, dtype=jnp.float64)

    def spatial_injection_fn(y_all_t, x_pred_all, P_pred_all, t):
        u_mean = x_pred_all[:, 0, 0]
        u_variance = P_pred_all[:, 0, 0]
        local_mean = u_mean[_stencil_indices]
        local_covariance = jax.vmap(jnp.diag)(u_variance[_stencil_indices])
        ux_mean, ux_variance = jax.vmap(
            lambda m, c: local_unscented_moments(m, c, _local_ux)
        )(local_mean, local_covariance)
        _, product_variance = jax.vmap(burgers_local_product_moments)(
            local_mean, local_covariance, _ux_weights
        )
        product_operator_error = (u_mean**2 + u_variance) * _operator_error
        y_out = y_all_t.at[:, 1].set(0.0).at[:, 2].set(ux_mean)
        shock_weight = 1.0 + (jnp.abs(ux_mean) / _ux_scale) ** 2
        zeros = jnp.zeros((N_x,), dtype=jnp.float64)
        R_eff = jnp.stack(
            [
                jnp.stack([jnp.full((N_x,), _R_u), zeros, zeros], axis=-1),
                jnp.stack([zeros, jnp.full((N_x,), _R_pde), zeros], axis=-1),
                jnp.stack(
                    [
                        zeros,
                        zeros,
                        _R_ux_base * shock_weight
                        + gamma2 * _operator_error
                        + ux_variance,
                    ],
                    axis=-1,
                ),
            ],
            axis=-2,
        )
        return y_out, R_eff

    return spatial_injection_fn


spatial_injection_fn = make_spatial_injection_fn(1.0)

ux0 = _ux_injection_observed[:, 0]
x0 = jnp.array(
    np.stack([id_u_meas[:, 0], np.zeros(N_x), ux0, np.zeros(N_x)], axis=1)[:, :, None],
    dtype=jnp.float64,
)
P0 = jnp.tile(
    jnp.diag(jnp.array([1e-5, 5e-2, 1e-4, 5e-2], dtype=jnp.float64))[None],
    (N_x, 1, 1),
)

kf = SpatialKalmanFilterSmoother(jitter=1e-7, spatial_injection_fn=spatial_injection_fn)
lib = ComponentLibrary.from_regularities(regularities=[1, 0, 0], dt=dt)
dec = Decoder(kf=kf, library=lib, H=H_id, R=R)
mdl = InferenceModel(decoder=dec, spatial=True, independent=True, rng_seed=seed, rank=4)

print("State: [u, u_dot, u_x, eta]")
print("Latent PDE balance: u_dot + eta = 0")
print("Injected pseudo-measurement: u_x = 50/50 central-TVD blend")
print("No true id_eta is used in x0 or measurements.")
print("R diag:", np.diag(np.array(R)))


param_samples, losses = mdl.train(
    observations=y_train,
    x0=x0,
    P0=P0,
    iterations=500,
    learning_rate=8e-3,
    clip_norm=5.0,
    posterior_samples=120,
)

plt.figure(figsize=(7, 3))
plt.plot(losses)
plt.xlabel("iteration")
plt.ylabel("ELBO loss")
plt.title("Identification training loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("median lambdas:", np.array(jnp.median(param_samples["lambda_samples"], axis=0)))
print("median sigmas :", np.array(jnp.median(param_samples["sigma_samples"], axis=0)))


_lambda_median = jnp.median(param_samples["lambda_samples"], axis=0)
_sigma_median = jnp.median(param_samples["sigma_samples"], axis=0)
_corr_median = (
    jnp.median(param_samples["corr_factor_samples"], axis=0)
    if "corr_factor_samples" in param_samples
    else jnp.eye(_lambda_median.shape[0], dtype=jnp.float64)
)
_provisional_filter = dec.spatial_forward(
    y_all=jnp.array(y_meas, dtype=jnp.float64),
    lmbdas=_lambda_median,
    sigmas=_sigma_median,
    cholesky_noise_factor=_corr_median,
    x0_all=x0,
    P0_all=P0,
    run_smoother=False,
)
_x_pred_provisional = np.asarray(_provisional_filter["x_pred_hist"])
_P_pred_provisional = np.asarray(_provisional_filter["P_pred_hist"])
_u_mean_provisional = jnp.asarray(_x_pred_provisional[:, :, 0])
_u_variance_provisional = jnp.asarray(_P_pred_provisional[:, :, 0, 0])
_local_mean_provisional = jnp.transpose(
    _u_mean_provisional[_stencil_indices], (0, 2, 1)
)
_local_variance_provisional = jnp.transpose(
    _u_variance_provisional[_stencil_indices], (0, 2, 1)
)
_local_covariance_provisional = jax.vmap(jax.vmap(jnp.diag))(
    _local_variance_provisional
)
_weights_provisional = jnp.broadcast_to(
    _ux_weights[:, None, :], _local_mean_provisional.shape
)
_product_mean, _product_variance = jax.vmap(jax.vmap(burgers_local_product_moments))(
    _local_mean_provisional, _local_covariance_provisional, _weights_provisional
)
_product_operator_error = (
    _u_mean_provisional**2 + _u_variance_provisional
) * _operator_error[:, None]
_ux_mean_provisional, _ux_variance_provisional = jax.vmap(
    jax.vmap(lambda m, c: local_unscented_moments(m, c, _local_ux))
)(_local_mean_provisional, _local_covariance_provisional)
_shock_weight_provisional = (
    1.0 + (np.abs(np.asarray(_ux_mean_provisional)) / float(_ux_scale)) ** 2
)
_ux_residual = np.asarray(_ux_mean_provisional) - _x_pred_provisional[:, :, 2]
_ux_pred_variance = np.maximum(_P_pred_provisional[:, :, 2, 2], 0.0)
_gamma2 = fit_physics_variance_scale(
    _ux_residual[:, :train_idx],
    np.asarray(_operator_error)[:, None],
    _ux_pred_variance[:, :train_idx]
    + np.asarray(_ux_variance_provisional)[:, :train_idx],
    _R_ux_base * _shock_weight_provisional[:, :train_idx],
)
kf = SpatialKalmanFilterSmoother(
    jitter=1e-7, spatial_injection_fn=make_spatial_injection_fn(_gamma2)
)
dec = Decoder(kf=kf, library=lib, H=H_id, R=R)
mdl = InferenceModel(decoder=dec, spatial=True, independent=True, rng_seed=seed, rank=4)
IDENTIFICATION_POSTERIOR_SAMPLES = 120
result_id = mdl.infer(
    observations=jnp.array(y_meas, dtype=jnp.float64),
    posterior_params=param_samples,
    x0=x0,
    P0=P0,
    smooth=True,
    n_samples=IDENTIFICATION_POSTERIOR_SAMPLES,
)
_uncertainty_artifact = {
    "kernel_length_scale": float(_kernel_length_scale),
    "gamma2": float(_gamma2),
    "gamma2_E_L": uncertainty_contribution_summary(
        _gamma2 * np.asarray(_operator_error)
    ),
    "Sigma_spl": uncertainty_contribution_summary(_product_variance),
    "R_phys": uncertainty_contribution_summary(
        float(R[2, 2])
        + _gamma2 * np.asarray(_operator_error)[:, None]
        + np.asarray(_ux_variance_provisional)
    ),
}
(FIG_DIR / "inviscid_burgers_stitch_uncertainty.json").write_text(
    __import__("json").dumps(_uncertainty_artifact, indent=2)
)

mean_id = np.array(result_id.mean)
cov_id = np.array(result_id.cov)
u_id_pred = mean_id[:, :, 0]
udot_id_pred = mean_id[:, :, 1]
ux_id_state = mean_id[:, :, 2]
ux_id_pred = central_dx_np(u_id_pred)
eta_id_pred = mean_id[:, :, 3]
resid_id = udot_id_pred + eta_id_pred

std_u_id = np.sqrt(np.maximum(cov_id[:, :, 0, 0], 0.0))
std_ux_id = np.sqrt(np.maximum(cov_id[:, :, 2, 2], 0.0))
std_eta_id = np.sqrt(np.maximum(cov_id[:, :, 3, 3], 0.0))

plot_spatial_panels(
    truths=[id_u, id_ux, id_eta],
    preds=[u_id_pred, ux_id_state, eta_id_pred],
    stds=[std_u_id, std_ux_id, std_eta_id],
    names=[r"$u(x,t)$", r"$u_x(x,t)$", r"$\eta(x,t)$"],
    title="Inviscid Burgers Identification -- latent eta CoDyna smoother",
    train_idx=train_idx,
    save_path=FIG_DIR / "inviscid_burgers_identification_results.png",
)

print(f"ID RMSE u          : {np.sqrt(np.mean((u_id_pred - id_u) ** 2)):.5f}")
print(f"ID RMSE u_x state  : {np.sqrt(np.mean((ux_id_state - id_ux) ** 2)):.5f}")
print(f"ID RMSE u_x centered: {np.sqrt(np.mean((ux_id_pred - id_ux) ** 2)):.5f}")
print(f"ID RMSE eta latent : {np.sqrt(np.mean((eta_id_pred - id_eta) ** 2)):.5f}")
print(f"ID residual RMS u_dot + eta: {np.sqrt(np.mean(resid_id**2)):.5f}")


class _MapperView:
    def __init__(self, result, t_end):
        self.mean = np.array(result.mean)[:, 5:t_end, :]
        self.cov = np.array(result.cov)[:, 5:t_end, :, :]


mapper = MappingModel(
    state_indices=[0, 2],
    min_degree=2,
    eta_index=3,
    use_kernel_basis=False,
    degree=3,
    k_target=1,
    epochs=5000,
    warmup_epochs=200,
    lr=3e-3,
    lr_lam=1e-4,
    lam_init=5e-3,
    lam_max=0.5,
    train_threshold=0.5,
    eval_threshold=0.5,
    prior_sigma0=10.0,
    dual_update_every=50,
    use_soft_mask=False,
    show_progress=False,
    seed=42,
)
mapper_result = mapper.fit(_MapperView(result_id, train_idx), per_partition=False)[0]

_mapper_mean = mean_id[:, 5:train_idx, :]
_mapper_cov = cov_id[:, 5:train_idx, :, :]
_mapper_u = _mapper_mean[:, :, 0]
_mapper_ux_stitched = _ux_injection_uniform_np(_mapper_u)
_mapper_ux_central = central_dx_np(_mapper_u)
BURGERS_MAPPER_REFIT = refit_burgers_mapper_coefficient(
    _mapper_mean,
    _mapper_cov,
    _mapper_ux_stitched,
    _mapper_ux_central,
    smooth_threshold=0.1,
)
mapper_result = apply_scalar_mapper_refit(mapper_result, BURGERS_MAPPER_REFIT)
MAPPER_COEFFICIENT_SOURCE = "smooth-region-stitched-posterior-refit"

print("Active terms:", mapper_result.active_names)
print("Weights     :", mapper_result.active_weights)

mapper_feature_train = mean_id[:, 5:train_idx, :][
    :, :, mapper_result.state_indices
].reshape(-1, len(mapper_result.state_indices))
mapper_feature_lo = np.quantile(mapper_feature_train, 0.001, axis=0)
mapper_feature_hi = np.quantile(mapper_feature_train, 0.999, axis=0)
mapper_feature_pad = 0.25 * np.maximum(mapper_feature_hi - mapper_feature_lo, 1e-6)
mapper_feature_lo = mapper_feature_lo - mapper_feature_pad
mapper_feature_hi = mapper_feature_hi + mapper_feature_pad
mapper_eta_train = eta_id_pred[:, 5:train_idx].reshape(-1)
mapper_eta_lo = float(np.quantile(mapper_eta_train, 0.001))
mapper_eta_hi = float(np.quantile(mapper_eta_train, 0.999))
mapper_eta_pad = 0.25 * max(mapper_eta_hi - mapper_eta_lo, 1e-6)
mapper_eta_lo -= mapper_eta_pad
mapper_eta_hi += mapper_eta_pad


def clip_mapper_features_np(X_state):
    X_safe = np.asarray(X_state, dtype=np.float64).copy()
    idx = np.asarray(mapper_result.state_indices, dtype=int)
    X_safe[..., idx] = np.clip(X_safe[..., idx], mapper_feature_lo, mapper_feature_hi)
    return X_safe


print("Mapper feature support [lo, hi]:")
for name, lo, hi in zip(
    [f"state_{i}" for i in mapper_result.state_indices],
    mapper_feature_lo,
    mapper_feature_hi,
):
    print(f"  {name}: [{lo:.4g}, {hi:.4g}]")
print(f"  eta: [{mapper_eta_lo:.4g}, {mapper_eta_hi:.4g}]")

features_id = clip_mapper_features_np(mean_id).reshape(-1, 4)
eta_mapper_flat, eta_mapper_var_flat = mapper_result.predict(features_id)
eta_mapper = eta_mapper_flat.reshape(N_x, N_t)
eta_mapper_std = np.sqrt(np.maximum(eta_mapper_var_flat.reshape(N_x, N_t), 0.0))

print(
    f"Mapper RMSE train: {np.sqrt(np.mean((eta_mapper[:, :train_idx] - id_eta[:, :train_idx]) ** 2)):.5f}"
)
print(
    f"Mapper RMSE test : {np.sqrt(np.mean((eta_mapper[:, train_idx:] - id_eta[:, train_idx:]) ** 2)):.5f}"
)
