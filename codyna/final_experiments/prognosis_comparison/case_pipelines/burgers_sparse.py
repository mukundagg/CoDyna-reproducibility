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
    local_unscented_moments,
    squared_exponential_stencil_error,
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


def heatmap(ax, fld, title, cmap="Spectral", vmin=None, vmax=None):
    im = ax.imshow(
        fld,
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


def rusanov_flux_div_np(u_vec):
    u_r = np.roll(u_vec, -1)
    flux = 0.5 * u_vec**2
    flux_r = 0.5 * u_r**2
    a = np.maximum(np.abs(u_vec), np.abs(u_r))
    flux_half = 0.5 * (flux + flux_r) - 0.5 * a * (u_r - u_vec)
    return (flux_half - np.roll(flux_half, 1)) / dx


def rusanov_flux_div_jax(u_vec, theta):
    u_r = jnp.roll(u_vec, -1)
    flux = 0.5 * theta * u_vec**2
    flux_r = 0.5 * theta * u_r**2
    a = jnp.maximum(jnp.abs(theta * u_vec), jnp.abs(theta * u_r))
    flux_half = 0.5 * (flux + flux_r) - 0.5 * a * (u_r - u_vec)
    return (flux_half - jnp.roll(flux_half, 1)) / dx


def rusanov_ux_jax(u_vec, eps=5e-2):
    eta_flux = rusanov_flux_div_jax(u_vec, 1.0)  # nominal diagnostic only
    sign = jnp.where(u_vec >= 0.0, 1.0, -1.0)
    u_safe = jnp.where(jnp.abs(u_vec) > eps, u_vec, sign * eps)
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


def tvd_dx_jax(u_vec):
    du_left = (u_vec - jnp.roll(u_vec, 1)) / dx
    du_right = (jnp.roll(u_vec, -1) - u_vec) / dx
    same_sign = du_left * du_right > 0.0
    return jnp.where(
        same_sign,
        jnp.sign(du_left) * jnp.minimum(jnp.abs(du_left), jnp.abs(du_right)),
        0.0,
    )


def smooth_periodic_np(v_vec):
    return 0.25 * np.roll(v_vec, 1) + 0.5 * v_vec + 0.25 * np.roll(v_vec, -1)


def smooth_periodic_jax(v_vec):
    return 0.25 * jnp.roll(v_vec, 1) + 0.5 * v_vec + 0.25 * jnp.roll(v_vec, -1)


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


def _signal_limits(truth, pred, name):
    if name.startswith("$u("):
        return float(min(np.nanmin(truth), np.nanmin(pred))), float(
            max(np.nanmax(truth), np.nanmax(pred))
        )
    combined_abs = np.abs(np.concatenate([np.ravel(truth), np.ravel(pred)]))
    vmax = float(np.nanpercentile(combined_abs, 99.5))
    return -max(vmax, 1e-12), max(vmax, 1e-12)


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


N_OBS = 128
rng_sparse = np.random.default_rng(42)
obs_idx = np.sort(rng_sparse.choice(N_x, N_OBS, replace=False))  # (N_OBS,)
x_obs = x_vec[obs_idx]  # (N_OBS,) non-uniform spatial coords
u_obs_sparse = id_u_meas[obs_idx, :]  # (N_OBS, N_t) noisy observations
eta_obs_sparse = id_eta[obs_idx, :]  # (N_OBS, N_t) for metrics only

_dx_right_np = np.diff(x_obs, append=x_obs[0] + DOMAIN)  # (N_OBS,)
_dx_left_np = np.diff(x_obs, prepend=x_obs[-1] - DOMAIN)  # (N_OBS,)
_dx_right_jax = jnp.array(_dx_right_np, dtype=jnp.float64)
_dx_left_jax = jnp.array(_dx_left_np, dtype=jnp.float64)

print(f"Sparse  : N_OBS={N_OBS}, obs_idx range [{obs_idx[0]}, {obs_idx[-1]}]")
print(f"dx_right: min={_dx_right_np.min():.5f}  max={_dx_right_np.max():.5f}")
print(f"dx_left : min={_dx_left_np.min():.5f}   max={_dx_left_np.max():.5f}")


UX_INJECTION_MODE = "blend50central"  # "tvd", "central", or "blend50central"


def tvd_ux_nonuniform_np(u_vec, dx_left, dx_right):
    dl = (u_vec - np.roll(u_vec, 1)) / dx_left
    dr = (np.roll(u_vec, -1) - u_vec) / dx_right
    same_sign = dl * dr > 0.0
    return np.where(same_sign, np.sign(dl) * np.minimum(np.abs(dl), np.abs(dr)), 0.0)


def central_ux_nonuniform_np(u_vec, dx_left, dx_right):
    u_left = np.roll(u_vec, 1)
    u_right = np.roll(u_vec, -1)
    return (
        -(dx_right / (dx_left * (dx_left + dx_right))) * u_left
        + ((dx_right - dx_left) / (dx_left * dx_right)) * u_vec
        + (dx_left / (dx_right * (dx_left + dx_right))) * u_right
    )


def ux_injection_nonuniform_np(u_vec, dx_left, dx_right, mode=UX_INJECTION_MODE):
    ux_tvd = tvd_ux_nonuniform_np(u_vec, dx_left, dx_right)
    if mode == "tvd":
        return ux_tvd
    ux_central = central_ux_nonuniform_np(u_vec, dx_left, dx_right)
    if mode == "central":
        return ux_central
    if mode == "blend50central":
        return 0.5 * ux_tvd + 0.5 * ux_central
    raise ValueError(f"Unknown UX_INJECTION_MODE={mode!r}")


ux_sparse_injection = np.column_stack(
    [
        ux_injection_nonuniform_np(u_obs_sparse[:, k], _dx_left_np, _dx_right_np)
        for k in range(N_t)
    ]
)  # (N_OBS, N_t)

ux_true_sparse = id_ux[obs_idx, :]  # (N_OBS, N_t) true u_x at obs locs
diff = ux_sparse_injection - ux_true_sparse

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
extent = [t_vec[0], t_vec[-1], 0, N_OBS]
kw = dict(aspect="auto", origin="lower", extent=extent, cmap="RdBu_r")

vmax = float(max(np.abs(ux_true_sparse).max(), np.abs(ux_sparse_injection).max()))
im0 = axes[0].imshow(ux_true_sparse, vmin=-vmax, vmax=vmax, **kw)
im1 = axes[1].imshow(ux_sparse_injection, vmin=-vmax, vmax=vmax, **kw)
dmax = float(np.abs(diff).max())
im2 = axes[2].imshow(diff, vmin=-dmax, vmax=dmax, **kw)

for ax, im, title in zip(
    axes,
    [im0, im1, im2],
    [
        r"True $u_x$ (sliced to obs locs)",
        rf"{UX_INJECTION_MODE} $u_x$ (128 sparse obs)",
        rf"Difference  {UX_INJECTION_MODE} $-$ true",
    ],
):
    ax.set_title(title)
    ax.set_xlabel("t")
    ax.set_ylabel("obs index")
    fig.colorbar(im, ax=ax, shrink=0.85)

plt.suptitle(rf"{UX_INJECTION_MODE} $u_x$ vs true $u_x$  (128 sparse obs)")
plt.tight_layout()
plt.show()

print(f"u_x difference ({UX_INJECTION_MODE} - true):")
print(f"  RMSE : {float(np.sqrt(np.mean(diff**2))):.4e}")
print(f"  MAE  : {float(np.mean(np.abs(diff))):.4e}")
print(f"  Max  : {float(np.abs(diff).max()):.4e}")


H_id = jnp.array(
    [
        [1, 0, 0, 0],  # y[0] = u
        [0, 1, 0, 1],  # y[1] = u_dot + eta  (PDE balance, target=0)
        [0, 0, 1, 0],  # y[2] = u_x_state
    ],
    dtype=jnp.float64,
)

y_meas = np.stack(
    [u_obs_sparse, np.zeros_like(u_obs_sparse), np.zeros_like(u_obs_sparse)], axis=-1
).astype(np.float64)  # (N_OBS, N_t, 3)
y_train = jnp.array(y_meas[:, :train_idx, :], dtype=jnp.float64)

_R_u = 1e-8
_R_pde = 5e-5
_R_ux_base = 1e-8
_ux_scale = jnp.asarray(
    float(np.percentile(np.abs(ux_sparse_injection), 95)), dtype=jnp.float64
)

R = jnp.diag(jnp.array([_R_u, _R_pde, _R_ux_base], dtype=jnp.float64))


def ux_injection_nonuniform_jax(u_obs):
    dl = (u_obs - jnp.roll(u_obs, 1)) / _dx_left_jax
    dr = (jnp.roll(u_obs, -1) - u_obs) / _dx_right_jax
    same_sign = dl * dr > 0.0
    ux_tvd = jnp.where(
        same_sign, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0
    )

    u_left = jnp.roll(u_obs, 1)
    u_right = jnp.roll(u_obs, -1)
    ux_central = (
        -(_dx_right_jax / (_dx_left_jax * (_dx_left_jax + _dx_right_jax))) * u_left
        + ((_dx_right_jax - _dx_left_jax) / (_dx_left_jax * _dx_right_jax)) * u_obs
        + (_dx_left_jax / (_dx_right_jax * (_dx_left_jax + _dx_right_jax))) * u_right
    )

    if UX_INJECTION_MODE == "tvd":
        return ux_tvd
    if UX_INJECTION_MODE == "central":
        return ux_central
    if UX_INJECTION_MODE == "blend50central":
        return 0.5 * ux_tvd + 0.5 * ux_central
    raise ValueError(f"Unknown UX_INJECTION_MODE={UX_INJECTION_MODE!r}")


_stencil_indices = jnp.stack(
    [
        jnp.roll(jnp.arange(N_OBS), 1),
        jnp.arange(N_OBS),
        jnp.roll(jnp.arange(N_OBS), -1),
    ],
    axis=1,
)
_central_weights = jnp.stack(
    [
        -_dx_right_jax / (_dx_left_jax * (_dx_left_jax + _dx_right_jax)),
        (_dx_right_jax - _dx_left_jax) / (_dx_left_jax * _dx_right_jax),
        _dx_left_jax / (_dx_right_jax * (_dx_left_jax + _dx_right_jax)),
    ],
    axis=1,
)
_kernel_length_scale = fit_squared_exponential_length_scale(
    x_obs, u_obs_sparse[:, :train_idx], periodic_length=DOMAIN
)
_operator_error = squared_exponential_stencil_error(
    _central_weights,
    jnp.stack([-_dx_left_jax, jnp.zeros(N_OBS), _dx_right_jax], axis=1),
    _kernel_length_scale,
    1,
)


def _local_ux(values, h_left, h_right):
    dl = (values[1] - values[0]) / h_left
    dr = (values[2] - values[1]) / h_right
    tvd = jnp.where(
        dl * dr > 0.0, jnp.sign(dl) * jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.0
    )
    weights = jnp.stack(
        [
            -h_right / (h_left * (h_left + h_right)),
            (h_right - h_left) / (h_left * h_right),
            h_left / (h_right * (h_left + h_right)),
        ]
    )
    central = jnp.dot(weights, values)
    return (
        tvd
        if UX_INJECTION_MODE == "tvd"
        else central
        if UX_INJECTION_MODE == "central"
        else 0.5 * (tvd + central)
    )


def make_spatial_injection_fn(gamma2):
    gamma2 = jnp.asarray(gamma2, dtype=jnp.float64)

    def spatial_injection_fn(y_all_t, x_pred_all, P_pred_all, t):
        u_mean = x_pred_all[:, 0, 0]
        u_variance = P_pred_all[:, 0, 0]
        local_mean = u_mean[_stencil_indices]
        local_covariance = jax.vmap(jnp.diag)(u_variance[_stencil_indices])
        ux, ux_variance = jax.vmap(
            lambda m, c, hl, hr: local_unscented_moments(
                m, c, lambda values: _local_ux(values, hl, hr)
            )
        )(local_mean, local_covariance, _dx_left_jax, _dx_right_jax)
        _, product_variance = jax.vmap(burgers_local_product_moments)(
            local_mean, local_covariance, _central_weights
        )
        product_operator_error = (u_mean**2 + u_variance) * _operator_error
        y_out = y_all_t.at[:, 1].set(0.0).at[:, 2].set(ux)
        shock_weight = 1.0 + (jnp.abs(ux) / _ux_scale) ** 2
        R00 = jnp.full((N_OBS,), _R_u, dtype=jnp.float64)
        R11 = jnp.full((N_OBS,), _R_pde, dtype=jnp.float64)
        R22 = _R_ux_base * shock_weight + gamma2 * _operator_error + ux_variance
        zeros = jnp.zeros((N_OBS,), dtype=jnp.float64)
        R_eff = jnp.stack(
            [
                jnp.stack([R00, zeros, zeros], axis=-1),
                jnp.stack([zeros, R11, zeros], axis=-1),
                jnp.stack([zeros, zeros, R22], axis=-1),
            ],
            axis=-2,
        )  # (N_OBS, 3, 3)
        return y_out, R_eff

    return spatial_injection_fn


spatial_injection_fn = make_spatial_injection_fn(1.0)

ux0_sparse = ux_injection_nonuniform_np(u_obs_sparse[:, 0], _dx_left_np, _dx_right_np)
x0 = jnp.array(
    np.stack(
        [u_obs_sparse[:, 0], np.zeros(N_OBS), ux0_sparse, np.zeros(N_OBS)], axis=1
    )[:, :, None],
    dtype=jnp.float64,
)  # (N_OBS, 4, 1)
P0 = jnp.tile(
    jnp.diag(jnp.array([1e-5, 5e-2, 1e-4, 5e-2], dtype=jnp.float64))[None],
    (N_OBS, 1, 1),
)  # (N_OBS, 4, 4)

kf = SpatialKalmanFilterSmoother(jitter=1e-7, spatial_injection_fn=spatial_injection_fn)
lib = ComponentLibrary.from_regularities(regularities=[1, 0, 0], dt=dt)
dec = Decoder(kf=kf, library=lib, H=H_id, R=R)
mdl = InferenceModel(decoder=dec, spatial=True, independent=True, rng_seed=seed, rank=4)

print("State    : [u, u_dot, u_x, eta]")
print(f"u_x      : {UX_INJECTION_MODE}, computed inside injection fn (JAX-traced)")
print("R[2,2]   : shock-adaptive  R_base * (1 + (|u_x|/scale)^2)")
print("Obs locs :", N_OBS, "/", N_x)
print("R base diag:", np.diag(np.array(R)))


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
plt.title("Identification training loss  (sparse sensors)")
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
    _central_weights[:, None, :], _local_mean_provisional.shape
)
_product_mean, _product_variance = jax.vmap(jax.vmap(burgers_local_product_moments))(
    _local_mean_provisional, _local_covariance_provisional, _weights_provisional
)
_product_operator_error = (
    _u_mean_provisional**2 + _u_variance_provisional
) * _operator_error[:, None]
_flat_local_mean = _local_mean_provisional.reshape((-1, 3))
_flat_local_covariance = _local_covariance_provisional.reshape((-1, 3, 3))
_ux_moments_provisional = jax.vmap(
    lambda m, c, hl, hr: local_unscented_moments(
        m, c, lambda values: _local_ux(values, hl, hr)
    )
)(
    _flat_local_mean,
    _flat_local_covariance,
    jnp.repeat(_dx_left_jax, N_t),
    jnp.repeat(_dx_right_jax, N_t),
)
_ux_mean_provisional = _ux_moments_provisional[0].reshape((N_OBS, N_t))
_ux_variance_provisional = _ux_moments_provisional[1].reshape((N_OBS, N_t))
_ux_residual = np.asarray(_ux_mean_provisional) - _x_pred_provisional[:, :, 2]
_ux_pred_variance = np.maximum(_P_pred_provisional[:, :, 2, 2], 0.0)
_shock_weight_provisional = (
    1.0 + (np.abs(np.asarray(_ux_mean_provisional)) / float(_ux_scale)) ** 2
)
_gamma2 = fit_physics_variance_scale(
    _ux_residual[:, :train_idx],
    np.asarray(_operator_error)[:, None],
    _ux_pred_variance[:, :train_idx]
    + np.asarray(_ux_variance_provisional)[:, :train_idx],
    (_R_ux_base * _shock_weight_provisional)[:, :train_idx],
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

mean_id = np.array(result_id.mean)  # (N_OBS, N_t, 4)
cov_id = np.array(result_id.cov)  # (N_OBS, N_t, 4, 4)
u_id_pred = mean_id[:, :, 0]
udot_id_pred = mean_id[:, :, 1]
ux_id_state = mean_id[:, :, 2]
eta_id_pred = mean_id[:, :, 3]
resid_id = udot_id_pred + eta_id_pred

std_u_id = np.sqrt(np.maximum(cov_id[:, :, 0, 0], 0.0))
std_ux_id = np.sqrt(np.maximum(cov_id[:, :, 2, 2], 0.0))
std_eta_id = np.sqrt(np.maximum(cov_id[:, :, 3, 3], 0.0))

id_u_sparse = id_u[obs_idx, :]
id_ux_sparse = id_ux[obs_idx, :]
id_eta_sparse = id_eta[obs_idx, :]

plot_spatial_panels(
    truths=[id_u_sparse, id_ux_sparse, id_eta_sparse],
    preds=[u_id_pred, ux_id_state, eta_id_pred],
    stds=[std_u_id, std_ux_id, std_eta_id],
    names=[r"$u(x,t)$", r"$u_x(x,t)$", r"$\eta(x,t)$"],
    title="Inviscid Burgers Identification -- sparse sensors (N_OBS=128/256)",
    train_idx=train_idx,
    save_path=FIG_DIR / "inviscid_burgers_sparse_identification_results.png",
)

print(f"ID RMSE u         : {np.sqrt(np.mean((u_id_pred - id_u_sparse) ** 2)):.5f}")
print(f"ID RMSE u_x state : {np.sqrt(np.mean((ux_id_state - id_ux_sparse) ** 2)):.5f}")
print(f"ID RMSE eta latent: {np.sqrt(np.mean((eta_id_pred - id_eta_sparse) ** 2)):.5f}")
print(f"ID residual RMS u_dot + eta: {np.sqrt(np.mean(resid_id**2)):.5f}")


class _MapperView:
    def __init__(self, result, t_end, subsample=2):
        mean = np.array(result.mean)[:, 5:t_end, :]
        cov = np.array(result.cov)[:, 5:t_end, :, :]
        self.mean = mean[::subsample]
        self.cov = cov[::subsample]


mapper = MappingModel(
    state_indices=[0, 2],
    min_degree=2,
    eta_index=3,
    use_kernel_basis=False,
    degree=3,
    k_target=1,
    epochs=30000,
    warmup_epochs=1000,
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
mapper_result = mapper.fit(
    _MapperView(result_id, train_idx, subsample=2), per_partition=False
)[0]

_mapper_mean = mean_id[:, 5:train_idx, :]
_mapper_cov = cov_id[:, 5:train_idx, :, :]
_mapper_u = _mapper_mean[:, :, 0]
_mapper_ux_stitched = np.column_stack(
    [
        ux_injection_nonuniform_np(_mapper_u[:, k], _dx_left_np, _dx_right_np)
        for k in range(_mapper_u.shape[1])
    ]
)
_mapper_ux_central = np.column_stack(
    [
        central_ux_nonuniform_np(_mapper_u[:, k], _dx_left_np, _dx_right_np)
        for k in range(_mapper_u.shape[1])
    ]
)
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
mapper_feature_lo -= mapper_feature_pad
mapper_feature_hi += mapper_feature_pad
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
eta_mapper = eta_mapper_flat.reshape(N_OBS, N_t)
eta_mapper_std = np.sqrt(np.maximum(eta_mapper_var_flat.reshape(N_OBS, N_t), 0.0))

print(
    f"Mapper RMSE train: {np.sqrt(np.mean((eta_mapper[:, :train_idx] - id_eta_sparse[:, :train_idx]) ** 2)):.5f}"
)
print(
    f"Mapper RMSE test : {np.sqrt(np.mean((eta_mapper[:, train_idx:] - id_eta_sparse[:, train_idx:]) ** 2)):.5f}"
)
