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
GIT_TOKEN = os.environ.get("GIT_TOKEN", "")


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

import jax.numpy as jnp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel
from codyna.model.mapper import MappingModel

print("jax x64:", jax.config.read("jax_enable_x64"))


EXPERIMENT_DIR = REPO_ROOT / "codyna" / "experiments"
CSV_PATH = EXPERIMENT_DIR / "datasets" / "fitzhugh_nagumo_data_updated.csv"
FIG_DIR = Path(
    os.environ.get(
        "CODYNA_PROGNOSIS_PLOT_DIR",
        "final_experiments/prognosis_comparison/results/plots",
    )
)
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(CSV_PATH)
t_vec = df["t"].to_numpy()
dt = float(t_vec[1] - t_vec[0])
N = len(df)
train_idx = int(0.8 * N)

A_FHN = 0.7
B_FHN = 0.8
TAU = 12.5

id_v = df["id_v"].to_numpy()
id_v_dot = df["id_v_dot"].to_numpy()
id_w = df["id_w"].to_numpy()
id_w_dot = df["id_w_dot"].to_numpy()
id_eta = df["id_eta"].to_numpy()
id_v_meas = df["id_v_meas"].to_numpy()
id_I_ext = df["id_I_ext"].to_numpy()

prog_v = df["prog_v"].to_numpy()
prog_v_dot = df["prog_v_dot"].to_numpy()
prog_w = df["prog_w"].to_numpy()
prog_w_dot = df["prog_w_dot"].to_numpy()
prog_eta = df["prog_eta"].to_numpy()
prog_I_ext = df["prog_I_ext"].to_numpy()

noise_std = float(np.std(id_v_meas - id_v))

eta_check = np.sqrt(np.mean((id_eta - id_v**3 / 3.0) ** 2))
prog_eta_check = np.sqrt(np.mean((prog_eta - prog_v**3 / 3.0) ** 2))
id_resid = np.sqrt(np.mean((id_v_dot - (id_v - id_eta - id_w + id_I_ext)) ** 2))
prog_resid = np.sqrt(
    np.mean((prog_v_dot - (prog_v - prog_eta - prog_w + prog_I_ext)) ** 2)
)

print(f"Dataset: {CSV_PATH}")
print(f"N={N}, dt={dt:.4f}, train_idx={train_idx}, noise_std={noise_std:.5f}")
print(f"eta=v^3/3 checks | ID RMSE={eta_check:.3e}, PROG RMSE={prog_eta_check:.3e}")
print(f"v equation residuals | ID={id_resid:.3e}, PROG={prog_resid:.3e}")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def plot_timeseries_panel(
    t, truths, preds, stds, labels, title, train_idx=None, step_t=None, save_path=None
):
    fig, axes = plt.subplots(
        len(labels), 3, figsize=(18, 3.2 * len(labels)), sharex=True, squeeze=False
    )
    fig.suptitle(title, fontsize=13)
    for row, (truth, pred, std, label) in enumerate(zip(truths, preds, stds, labels)):
        ax = axes[row, 0]
        ax.plot(t, truth, color="black", lw=1.2, label="true")
        ax.plot(t, pred, color="C0", lw=1.0, label="pred")
        ax.fill_between(
            t, pred - 2 * std, pred + 2 * std, color="C0", alpha=0.18, linewidth=0
        )
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="best")

        ax = axes[row, 1]
        ax.plot(t, std, color="C1", lw=1.0)
        ax.set_ylabel("std")
        ax.set_title(f"Posterior std: {label}")
        ax.grid(True, alpha=0.25)

        ax = axes[row, 2]
        ax.plot(t, truth - pred, color="C3", lw=0.9)
        ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
        ax.set_ylabel("true - pred")
        ax.set_title(f"Error: {label}")
        ax.grid(True, alpha=0.25)

        for ax in axes[row]:
            if train_idx is not None:
                ax.axvline(t[train_idx], color="0.3", lw=1.0, ls="--", alpha=0.8)
            if step_t is not None:
                ax.axvline(step_t, color="purple", lw=1.0, ls=":", alpha=0.9)
    for ax in axes[-1]:
        ax.set_xlabel("t")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def plot_phase(true_v, true_w, pred_v, pred_w, title, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True, sharey=True)
    axes[0].plot(true_v, true_w, color="black", lw=1.0)
    axes[0].set_title("True")
    axes[1].plot(pred_v, pred_w, color="C0", lw=1.0)
    axes[1].set_title("Predicted")
    for ax in axes:
        ax.set_xlabel("v")
        ax.set_ylabel("w")
        ax.grid(True, alpha=0.25)
    fig.suptitle(title, fontsize=13)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.show()


def mapper_predict_jax(v_scalar, mu, Sigma, exponents):
    feature = jnp.array([v_scalar], dtype=jnp.float64)
    phi = jnp.prod(feature[None, :] ** exponents, axis=-1)
    mean = phi @ mu
    var = phi @ Sigma @ phi
    return mean, jnp.maximum(var, 0.0)


y_meas_id = np.column_stack(
    [
        id_v_meas,
        np.full(N, A_FHN / TAU),
        id_I_ext,
    ]
).astype(np.float64)
y_train_id = jnp.array(y_meas_id[:train_idx], dtype=jnp.float64)

H_id = jnp.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0 / TAU, 0.0, B_FHN / TAU, 1.0, 0.0],
        [-1.0, 1.0, 1.0, 0.0, 1.0],
    ],
    dtype=jnp.float64,
)

R_id = jnp.diag(
    jnp.array(
        [
            2.0 * noise_std**2,
            1e-6,
            1e-7,
        ],
        dtype=jnp.float64,
    )
)

x0_id = jnp.array(
    [
        [id_v[0]],
        [id_v_dot[0]],
        [id_w[0]],
        [id_w_dot[0]],
        [id_eta[0]],
    ],
    dtype=jnp.float64,
)

P0_id = jnp.diag(jnp.array([1e-8, 1e-4, 1e-6, 1e-4, 1e-4], dtype=jnp.float64))

kf_id = SquareRootKalmanFilterSmoother()
lib = ComponentLibrary.from_regularities(regularities=[1, 1, 0], dt=dt)
dec_id = Decoder(kf=kf_id, library=lib, H=H_id, R=R_id)
mdl_id = InferenceModel(rng_seed=seed, decoder=dec_id)

print("State: [v, v_dot, w, w_dot, eta]")
print("Embedded physics: v_dot = v - eta - w + I_ext,  eta = v^3/3")
print("R diag:", np.diag(np.array(R_id)))


param_samples_id, losses_id = mdl_id.train(
    observations=y_train_id[jnp.newaxis, :, :],
    x0=x0_id[jnp.newaxis, ...],
    P0=P0_id[jnp.newaxis, ...],
    iterations=500,
    learning_rate=1e-2,
    clip_norm=5.0,
    posterior_samples=120,
)

plt.figure(figsize=(7, 3))
plt.plot(losses_id)
plt.xlabel("iteration")
plt.ylabel("ELBO loss")
plt.title("FHN identification training loss")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print(
    "median lambdas:", np.array(jnp.median(param_samples_id["lambda_samples"], axis=0))
)
print(
    "median sigmas :", np.array(jnp.median(param_samples_id["sigma_samples"], axis=0))
)


result_id = mdl_id.infer(
    observations=jnp.array(y_meas_id, dtype=jnp.float64)[jnp.newaxis, :, :],
    posterior_params=param_samples_id,
    x0=x0_id[jnp.newaxis, ...],
    P0=P0_id[jnp.newaxis, ...],
    smooth=True,
)

mean_id = np.array(result_id.mean).squeeze()
cov_id = np.array(result_id.cov).squeeze()

v_id_pred = mean_id[:, 0]
vdot_id_pred = mean_id[:, 1]
w_id_pred = mean_id[:, 2]
wdot_id_pred = mean_id[:, 3]
eta_id_pred = mean_id[:, 4]

std_v_id = np.sqrt(np.maximum(cov_id[:, 0, 0], 0.0))
std_w_id = np.sqrt(np.maximum(cov_id[:, 2, 2], 0.0))
std_eta_id = np.sqrt(np.maximum(cov_id[:, 4, 4], 0.0))

plot_timeseries_panel(
    t_vec,
    truths=[id_v, id_w, id_eta],
    preds=[v_id_pred, w_id_pred, eta_id_pred],
    stds=[std_v_id, std_w_id, std_eta_id],
    labels=[r"$v(t)$", r"$w(t)$", r"$\eta(t)=v^3/3$"],
    title="FitzHugh-Nagumo Identification -- GP-SDE Smoother",
    train_idx=train_idx,
    save_path=FIG_DIR / "fitzhugh_nagumo_identification_results.png",
)
plot_phase(
    id_v,
    id_w,
    v_id_pred,
    w_id_pred,
    "FHN Identification Phase Portrait",
    FIG_DIR / "fitzhugh_nagumo_identification_phase.png",
)

print(f"ID RMSE v   : {rmse(v_id_pred, id_v):.5f}")
print(f"ID RMSE w   : {rmse(w_id_pred, id_w):.5f}")
print(f"ID RMSE eta : {rmse(eta_id_pred, id_eta):.5f}")
print(
    f"ID residual RMS v_dot - (v - eta - w + I): {rmse(vdot_id_pred, v_id_pred - eta_id_pred - w_id_pred + id_I_ext):.5f}"
)
print(
    f"ID residual RMS w_dot - known RHS       : {rmse(wdot_id_pred, (v_id_pred + A_FHN - B_FHN * w_id_pred) / TAU):.5f}"
)


mapper = MappingModel(
    state_indices=[0],
    eta_index=4,
    degree=4,
    use_kernel_basis=False,
    k_target=1,
    epochs=4000,
    lr_lam=5e-3,
    lam_init=5e-2,
    warmup_epochs=800,
    dual_update_every=25,
    eval_threshold=0.49,
    show_progress=False,
    seed=42,
)
mapper_results = mapper.fit(result_id, per_partition=False)
mapper_result = mapper_results[0]

mean_s = np.array(result_id.mean).squeeze()
eta_mapped, eta_var_mapped = mapper_result.predict(mean_s)
eta_mapped = np.asarray(eta_mapped).reshape(-1)
eta_mapped_std = np.sqrt(np.maximum(np.asarray(eta_var_mapped).reshape(-1), 0.0))
mapper_var = float(
    np.nanmedian(np.maximum(np.asarray(eta_var_mapped).reshape(-1), 0.0))
)

rmse_train = rmse(eta_mapped[:train_idx], id_eta[:train_idx])
rmse_test = rmse(eta_mapped[train_idx:], id_eta[train_idx:])

print("MappingModel active terms :", mapper_result.active_names)
print("MappingModel weights      :", mapper_result.active_weights)
print(f"RMSE train: {rmse_train:.5f}  test: {rmse_test:.5f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
fig.suptitle(r"MappingModel -- FHN  $\eta=v^3/3$", fontsize=13)

axes[0].plot(t_vec, id_eta, color="black", lw=1.2, label="true eta")
axes[0].plot(t_vec, eta_mapped, color="C0", lw=1.0, label="MappingModel eta")
axes[0].fill_between(
    t_vec,
    eta_mapped - 2 * eta_mapped_std,
    eta_mapped + 2 * eta_mapped_std,
    color="C0",
    alpha=0.18,
)
axes[0].axvline(t_vec[train_idx], color="0.3", ls="--", lw=1.0)
axes[0].set_xlabel("t")
axes[0].set_ylabel(r"$\eta$")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8)

lim = float(max(np.max(np.abs(id_eta)), np.max(np.abs(eta_mapped)))) or 1.0
axes[1].scatter(
    id_eta[:train_idx],
    eta_mapped[:train_idx],
    s=4,
    alpha=0.35,
    color="steelblue",
    label="Train",
)
axes[1].scatter(
    id_eta[train_idx:],
    eta_mapped[train_idx:],
    s=4,
    alpha=0.35,
    color="darkorange",
    label="Test",
)
axes[1].plot([-lim, lim], [-lim, lim], "r--", lw=1.2)
axes[1].set_xlim([-lim, lim])
axes[1].set_ylim([-lim, lim])
axes[1].set_xlabel(r"True $\eta$")
axes[1].set_ylabel(r"MappingModel $\hat{\eta}$")
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
fig.savefig(
    FIG_DIR / "fitzhugh_nagumo_mapper_results.png", dpi=300, bbox_inches="tight"
)
plt.show()


def eta_from_mapper(v_, w_):
    state = np.array([[v_, 0.0, w_, 0.0, 0.0]], dtype=np.float64)
    eta_mean, _ = mapper_result.predict(state)
    return float(np.asarray(eta_mean).reshape(-1)[0])


def eta_array_from_mapper(v_arr, w_arr):
    states = np.column_stack(
        [
            v_arr,
            np.zeros_like(v_arr),
            w_arr,
            np.zeros_like(w_arr),
            np.zeros_like(v_arr),
        ]
    )
    eta_mean, eta_var = mapper_result.predict(states)
    return np.asarray(eta_mean), np.asarray(eta_var)


def fhn_mapper_rollout(v0, w0, I_ext, n_substeps=10):
    v = float(v0)
    w = float(w0)
    h = dt / n_substeps
    v_out = np.zeros(N)
    w_out = np.zeros(N)
    v_out[0] = v
    w_out[0] = w

    def rhs(v_, w_, I_):
        eta_ = eta_from_mapper(v_, w_)
        dv_ = v_ - eta_ - w_ + I_
        dw_ = (v_ + A_FHN - B_FHN * w_) / TAU
        return dv_, dw_

    for n in range(N - 1):
        for _ in range(n_substeps):
            I = float(I_ext[n])
            dv1, dw1 = rhs(v, w, I)
            dv2, dw2 = rhs(v + 0.5 * h * dv1, w + 0.5 * h * dw1, I)
            dv3, dw3 = rhs(v + 0.5 * h * dv2, w + 0.5 * h * dw2, I)
            dv4, dw4 = rhs(v + h * dv3, w + h * dw3, I)
            v += h * (dv1 + 2 * dv2 + 2 * dv3 + dv4) / 6.0
            w += h * (dw1 + 2 * dw2 + 2 * dw3 + dw4) / 6.0
        v_out[n + 1] = v
        w_out[n + 1] = w
    return v_out, w_out


v_virtual, w_virtual = fhn_mapper_rollout(prog_v[0], prog_w[0], prog_I_ext)
eta_virtual, eta_virtual_var = eta_array_from_mapper(v_virtual, w_virtual)
vdot_virtual = v_virtual - eta_virtual - w_virtual + prog_I_ext
wdot_virtual = (v_virtual + A_FHN - B_FHN * w_virtual) / TAU
mapper_var_for_prog = float(np.nanmedian(np.maximum(eta_virtual_var, 0.0)))
if not np.isfinite(mapper_var_for_prog) or mapper_var_for_prog <= 0:
    mapper_var_for_prog = mapper_var

H_prog = jnp.array(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0],
        [-1.0 / TAU, 0.0, B_FHN / TAU, 1.0, 0.0],
        [-1.0, 1.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ],
    dtype=jnp.float64,
)

R_prog_base = jnp.diag(
    jnp.array(
        [1e-6, 1e-6, 1e-6, 2e-5, max(mapper_var_for_prog, 1e-7)],
        dtype=jnp.float64,
    )
)

_v_virtual = jnp.array(v_virtual, dtype=jnp.float64)
_w_virtual = jnp.array(w_virtual, dtype=jnp.float64)
_I_prog = jnp.array(prog_I_ext, dtype=jnp.float64)
_eta_virtual = jnp.array(eta_virtual, dtype=jnp.float64)


def fhn_prog_injection_fn(y_t, x_pred, t, u_t=None):
    y_out = y_t.at[0].set(_v_virtual[t])
    y_out = y_out.at[1].set(_w_virtual[t])
    y_out = y_out.at[2].set(A_FHN / TAU)
    y_out = y_out.at[3].set(_I_prog[t])
    y_out = y_out.at[4].set(_eta_virtual[t])
    return y_out, R_prog_base


y_meas_prog = jnp.zeros((N, 5), dtype=jnp.float64)
x0_prog = jnp.array(
    [
        [prog_v[0]],
        [vdot_virtual[0]],
        [prog_w[0]],
        [wdot_virtual[0]],
        [eta_virtual[0]],
    ],
    dtype=jnp.float64,
)
P0_prog = jnp.diag(jnp.array([1e-8, 2e-3, 1e-8, 2e-3, 2e-3], dtype=jnp.float64))

kf_prog = SquareRootKalmanFilterSmoother(measurement_injection_fn=fhn_prog_injection_fn)
dec_prog = Decoder(kf=kf_prog, library=lib, H=H_prog, R=R_prog_base)
mdl_prog = InferenceModel(rng_seed=seed, decoder=dec_prog)

result_prog = mdl_prog.infer(
    observations=y_meas_prog[jnp.newaxis, :, :],
    posterior_params=param_samples_id,
    x0=x0_prog[jnp.newaxis, ...],
    P0=P0_prog[jnp.newaxis, ...],
    smooth=True,
)

mean_prog = np.array(result_prog.mean).squeeze()
cov_prog = np.array(result_prog.cov).squeeze()

v_prog_pred = mean_prog[:, 0]
vdot_prog_pred = mean_prog[:, 1]
w_prog_pred = mean_prog[:, 2]
wdot_prog_pred = mean_prog[:, 3]
eta_prog_pred = mean_prog[:, 4]

std_v_prog = np.sqrt(np.maximum(cov_prog[:, 0, 0], 0.0))
std_w_prog = np.sqrt(np.maximum(cov_prog[:, 2, 2], 0.0))
std_eta_prog = np.sqrt(np.maximum(cov_prog[:, 4, 4], 0.0))

step_candidates = np.where(np.abs(np.diff(prog_I_ext)) > 1e-12)[0]
step_t = t_vec[step_candidates[0] + 1] if len(step_candidates) else None

plot_timeseries_panel(
    t_vec,
    truths=[prog_v, prog_w, prog_eta],
    preds=[v_prog_pred, w_prog_pred, eta_prog_pred],
    stds=[std_v_prog, std_w_prog, std_eta_prog],
    labels=[r"$v(t)$", r"$w(t)$", r"$\eta_{mapper}(t)$"],
    title="FitzHugh-Nagumo Prognosis -- Mapper Eta + I_ext Injection",
    step_t=step_t,
    save_path=FIG_DIR / "fitzhugh_nagumo_prognosis_results.png",
)
plot_phase(
    prog_v,
    prog_w,
    v_prog_pred,
    w_prog_pred,
    "FHN Prognosis Phase Portrait",
    FIG_DIR / "fitzhugh_nagumo_prognosis_phase.png",
)

print(f"PROG RMSE v   : {rmse(v_prog_pred, prog_v):.5f}")
print(f"PROG RMSE w   : {rmse(w_prog_pred, prog_w):.5f}")
print(f"PROG RMSE eta : {rmse(eta_prog_pred, prog_eta):.5f}")
print(
    f"PROG residual RMS v_dot-(v-eta-w+I): {rmse(vdot_prog_pred, v_prog_pred - eta_prog_pred - w_prog_pred + prog_I_ext):.5f}"
)
print(
    f"PROG residual RMS w_dot-known RHS  : {rmse(wdot_prog_pred, (v_prog_pred + A_FHN - B_FHN * w_prog_pred) / TAU):.5f}"
)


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


import matplotlib.ticker as mticker
import scienceplots  # noqa: F401
from codyna.library.builder import discretize_lti_van_loan
from codyna.model.inferrer import dplr_ut_uq


def _exponent(name):
    return int(name.split("^")[1]) if "^" in name else 1


_act_names = list(mapper_result.active_names)
theta_mean_fhn = np.asarray(mapper_result.active_weights, dtype=np.float64).reshape(-1)
Sigma_theta_fhn = np.diag(
    np.asarray(mapper_result.active_variances, dtype=np.float64).reshape(-1)
)
Sigma_theta_fhn = 0.5 * (Sigma_theta_fhn + Sigma_theta_fhn.T) + 1e-16 * np.eye(
    theta_mean_fhn.size
)
_exps_fhn = np.array([_exponent(n) for n in _act_names], dtype=np.float64)

print(f"DPLR-UT mapper terms       : {_act_names}")
print(f"DPLR-UT theta mean         : {theta_mean_fhn}")
print(f"DPLR-UT Sigma_theta diag   : {np.diag(Sigma_theta_fhn)}")

Q_z_ut = np.zeros((2, 2), dtype=np.float64)
print(f"DPLR-UT Q_z sqrt-diag      : {np.sqrt(np.clip(np.diag(Q_z_ut), 0.0, None))}")


def _eta_theta_np(v_, theta_):
    return float(
        np.dot(np.power(float(v_), _exps_fhn), np.asarray(theta_, dtype=np.float64))
    )


def _fhn_rhs_theta(z_, theta_, I_):
    v_, w_ = float(z_[0]), float(z_[1])
    eta_ = _eta_theta_np(v_, theta_)
    dv_ = v_ - eta_ - w_ + float(I_)
    dw_ = (v_ + A_FHN - B_FHN * w_) / TAU
    return np.array([dv_, dw_], dtype=np.float64)


def fhn_step_ut(k, z, theta):
    z0 = np.asarray(z, dtype=np.float64).reshape(2)
    th = np.asarray(theta, dtype=np.float64).reshape(-1)
    h = dt / 10
    zcur = z0.copy()
    I_k = float(prog_I_ext[k])
    for _ in range(10):
        k1 = _fhn_rhs_theta(zcur, th, I_k)
        k2 = _fhn_rhs_theta(zcur + 0.5 * h * k1, th, I_k)
        k3 = _fhn_rhs_theta(zcur + 0.5 * h * k2, th, I_k)
        k4 = _fhn_rhs_theta(zcur + h * k3, th, I_k)
        zcur = zcur + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    return zcur


def f_eta_ut(k, z, theta):
    del k
    return _eta_theta_np(float(z[0]), np.asarray(theta, dtype=np.float64))


def f_vdot_ut(k, z, theta):
    eta_ = _eta_theta_np(float(z[0]), np.asarray(theta, dtype=np.float64))
    return float(z[0]) - eta_ - float(z[1]) + float(prog_I_ext[k])


def f_wdot_ut(k, z, theta):
    del theta
    return (float(z[0]) + A_FHN - B_FHN * float(z[1])) / TAU


_sig_var = float(np.var(v_virtual) + np.var(w_virtual))
_max_var = 4.0 * _sig_var

uq_fhn = dplr_ut_uq(
    trajectory=np.column_stack([v_virtual, w_virtual]),
    step_fn=fhn_step_ut,
    c_mean=theta_mean_fhn,
    Sigma_c=Sigma_theta_fhn,
    P0_z=np.zeros((2, 2), dtype=np.float64),
    Q_z=Q_z_ut,
    rank=None,  # default min(n_aug, 16); FHN is full ordinary augmented UT
    alpha=1.0,
    beta=2.0,
    kappa=0.0,
    max_var=_max_var,
    derived_fns={"eta": f_eta_ut, "vdot": f_vdot_ut, "wdot": f_wdot_ut},
    return_cov_state=True,
)

std_fhn = np.column_stack(
    [
        uq_fhn["std_state"][:, 0],
        uq_fhn["std_state"][:, 1],
        uq_fhn["std_derived"]["vdot"],
        uq_fhn["std_derived"]["eta"],
    ]
)

print(f"max_var cap : {_max_var:.4f}  (4 x signal var = {_sig_var:.4f})")
print("DPLR-UT FHN final 2-sigma bands:")
for i, name in enumerate(["v", "w", "v_dot", "eta"]):
    print(f"  {name:<6}: 2-sigma = {2.0 * std_fhn[-1, i]:.4f}")
print(f"Final ||P_zc||_F = {np.linalg.norm(uq_fhn['cov_cross'][-1]):.4e}")

_col = (5 / 255, 157 / 255, 245 / 255)
_labels = [r"$v(t)$", r"$w(t)$", r"$\dot{v}(t)$", r"$\eta(t)$"]
_pred = [v_virtual, w_virtual, vdot_virtual, eta_virtual]
_truth = [prog_v, prog_w, prog_v_dot, prog_eta]

step_candidates = np.where(np.abs(np.diff(prog_I_ext)) > 1e-12)[0]
step_t = t_vec[step_candidates[0] + 1] if len(step_candidates) else None

with plt.style.context(["science", "ieee"]):
    plt.rcParams.update({"text.usetex": False, "axes.unicode_minus": False})
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(2, 2, figsize=(9, 3.5), sharex=True)
    axes_flat = axes.flatten()

    for i, ax in enumerate(axes_flat):
        ax.fill_between(
            t_vec,
            _pred[i] - 2.0 * std_fhn[:, i],
            _pred[i] + 2.0 * std_fhn[:, i],
            color=_col,
            alpha=0.25,
            linewidth=0,
            label=r"$\pm 2\sigma$" if i == 0 else None,
        )
        ax.plot(t_vec, _pred[i], color="red", lw=1.2, label="Pred" if i == 0 else None)
        ax.plot(t_vec, _truth[i], "k--", lw=0.9, label="Truth" if i == 0 else None)
        if step_t is not None:
            ax.axvline(step_t, color="gray", lw=0.6, ls=":")
        ax.set_ylabel(_labels[i], fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
        if i >= 2:
            ax.set_xlabel(r"$t$ [s]", fontsize=8)
        ax.grid(alpha=0.25)

    fig.legend(
        *axes_flat[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.10),
        ncol=3,
        fontsize=7,
        frameon=True,
    )
    fig.tight_layout()
    plt.savefig(
        FIG_DIR / "fitzhugh_nagumo_prognosis_science_uq_dplr_ut.pdf",
        bbox_inches="tight",
        dpi=300,
    )
    plt.show()


import scienceplots  # noqa: F401
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def _one_orbit_idx(v, burn_frac=0.4):
    start = int(burn_frac * len(v))
    peaks = [
        start + i
        for i in range(1, len(v) - start - 1)
        if v[start + i] > v[start + i - 1] and v[start + i] > v[start + i + 1]
    ]
    if len(peaks) >= 2:
        return peaks[0], peaks[1] + 1
    return start, len(v)


def _covariance_tube(ax, mean, covariance, label=None):
    """Draw a 95% phase-space tube from the joint (v, w) covariance."""
    mean = np.asarray(mean, dtype=np.float64)
    covariance = np.asarray(covariance, dtype=np.float64)
    tangent = np.gradient(mean, axis=0)
    tangent_norm = np.linalg.norm(tangent, axis=1)
    tangent_norm = np.maximum(tangent_norm, 1e-12)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]]) / tangent_norm[:, None]
    normal_variance = np.einsum("ni,nij,nj->n", normal, covariance, normal)
    half_width = 1.96 * np.sqrt(np.maximum(normal_variance, 0.0))
    upper = mean + half_width[:, None] * normal
    lower = mean - half_width[:, None] * normal
    ax.fill(
        np.concatenate([upper[:, 0], lower[::-1, 0]]),
        np.concatenate([upper[:, 1], lower[::-1, 1]]),
        color=(5 / 255, 157 / 255, 245 / 255),
        alpha=0.28,
        edgecolor="none",
        zorder=2,
        label=label,
    )


_sc = np.where(np.abs(np.diff(prog_I_ext)) > 1e-12)[0]
_si = int(_sc[0] + 1) if len(_sc) else int(np.searchsorted(t_vec, 100.0))

with plt.style.context(["science", "ieee"]):
    plt.rcParams.update({"text.usetex": False, "axes.unicode_minus": False})
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.4))

    ax = axes[0]
    i0, i1 = _one_orbit_idx(v_id_pred)
    j0, j1 = _one_orbit_idx(id_v)
    pv, pw = v_id_pred[i0:i1], w_id_pred[i0:i1]
    tv, tw = id_v[j0:j1], id_w[j0:j1]
    _id_mean_vw = np.column_stack([v_id_pred, w_id_pred])
    _id_cov_vw = cov_id[:, [0, 2]][:, :, [0, 2]]
    _covariance_tube(
        ax,
        _id_mean_vw[i0:i1],
        _id_cov_vw[i0:i1],
        label="95% covariance tube",
    )
    ax.plot(pv, pw, color="tab:red", lw=1.2, zorder=3, label="Predicted")
    ax.plot(
        tv, tw, color="black", lw=1.0, ls="--", dashes=(4, 2), zorder=4, label="Truth"
    )
    ax.set_xlabel(r"$v$", fontsize=9)
    ax.set_ylabel(r"$w$", fontsize=9)
    ax.set_title("Identification", fontsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="both"))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="both"))
    ax.grid(True, color="lightgray", linewidth=0.5, alpha=0.7)

    ax = axes[1]

    pp0, pp1 = _one_orbit_idx(v_virtual[:_si])
    _v_orb, _w_orb = v_virtual[pp0:pp1], w_virtual[pp0:pp1]

    _v_post, _w_post = v_virtual[_si:], w_virtual[_si:]

    _pv = np.concatenate([_v_orb, [np.nan], _v_post])
    _pw = np.concatenate([_w_orb, [np.nan], _w_post])

    pt0, pt1 = _one_orbit_idx(prog_v[:_si])
    _tv = np.concatenate([prog_v[pt0:pt1], [np.nan], prog_v[_si:]])
    _tw = np.concatenate([prog_w[pt0:pt1], [np.nan], prog_w[_si:]])

    ax.plot(_pv, _pw, color="tab:red", lw=1.2, zorder=3, label="Predicted")
    ax.plot(
        _tv, _tw, color="black", lw=1.0, ls="--", dashes=(4, 2), zorder=4, label="Truth"
    )

    _prog_mean_vw = np.column_stack([v_virtual, w_virtual])
    _prog_cov_vw = np.asarray(uq_fhn["cov_state"], dtype=np.float64)
    _covariance_tube(ax, _prog_mean_vw[pp0:pp1], _prog_cov_vw[pp0:pp1])
    _covariance_tube(ax, _prog_mean_vw[_si:], _prog_cov_vw[_si:])

    _fv = np.concatenate([_pv[np.isfinite(_pv)], _tv[np.isfinite(_tv)]])
    _fw = np.concatenate([_pw[np.isfinite(_pw)], _tw[np.isfinite(_tw)]])
    _vm = 0.18 * (np.nanmax(_fv) - np.nanmin(_fv))
    _wm = 0.18 * (np.nanmax(_fw) - np.nanmin(_fw))
    ax.set_xlim(np.nanmin(_fv) - _vm, np.nanmax(_fv) + _vm)
    ax.set_ylim(np.nanmin(_fw) - _wm, np.nanmax(_fw) + _wm)

    ax.set_xlabel(r"$v$", fontsize=9)
    ax.set_ylabel(r"$w$", fontsize=9)
    ax.set_title("Prognosis", fontsize=9)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="both"))
    ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=4, prune="both"))
    ax.grid(True, color="lightgray", linewidth=0.5, alpha=0.7)

    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        lbls,
        loc="upper center",
        ncol=len(lbls),
        bbox_to_anchor=(0.5, 1.10),
        frameon=True,
        fancybox=False,
        framealpha=0.9,
        facecolor="#f9f9f9",
        edgecolor="#aaaaaa",
        borderpad=0.5,
        handlelength=1.8,
        columnspacing=1.0,
    )
    fig.tight_layout()
    plt.savefig(
        FIG_DIR / "fitzhugh_nagumo_phase_science_uq_dplr_ut.pdf",
        bbox_inches="tight",
        dpi=300,
    )
    plt.show()
