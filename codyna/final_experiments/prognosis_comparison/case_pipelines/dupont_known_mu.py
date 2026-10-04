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
import jax.numpy as jnp
import numpy as np
import pandas as pd


EXPERIMENT_DIR = REPO_ROOT / "codyna" / "experiments"
CSV_PATH = EXPERIMENT_DIR / "datasets" / "dupont_sdof.csv"
FIG_DIR = Path(
    os.environ.get(
        "CODYNA_PROGNOSIS_PLOT_DIR",
        "final_experiments/prognosis_comparison/results/plots",
    )
)
FIG_DIR.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(CSV_PATH)

A = 1.0  # effective mass
B = 2.0  # damping coefficient: eta = B*qdot (latent force)
C = 0.3  # contact geometry coupling
D = 2.0  # contact geometry offset
mu = 0.5  # mu < A/C=3.33: Painleve-FREE — sign(qdot) = active branch sign

t_vec = df["t"].to_numpy()
dt = float(t_vec[1] - t_vec[0])
N = len(t_vec)
T = N * dt
train_idx = int((0.8 * T) / dt)

x_true = np.column_stack([df["id_q"], df["id_qdot"], df["id_qddot"]])
eta_true = df["id_eta"].to_numpy()  # = B * qdot
truth_id = np.column_stack([x_true, eta_true])  # 4-col: [q, qdot, qddot, eta]

qddot_meas = df["id_qddot_meas"].to_numpy()
tau_meas = df["id_tau_meas"].to_numpy()
q_meas = df["id_q_meas"].to_numpy()
qdot_meas = df["id_qdot_meas"].to_numpy()

x0_4 = truth_id[0]  # [q0, qdot0, qddot0, eta0]
eta_dot0 = B * x0_4[2]  # eta' = B*qddot
x0_id = jnp.array([*x0_4, eta_dot0], dtype=jnp.float64).reshape(5, 1)
P0_id = jnp.eye(5, dtype=jnp.float64) * 1e-15

qddot_noise_std = float(np.std(qddot_meas - x_true[:, 2]))
q_noise_std = float(np.std(q_meas - x_true[:, 0]))

print(f"Dataset loaded: {CSV_PATH}  ({N} timesteps, dt={dt}s, T={T}s)")
print(f"mu={mu} < A/C={A / C:.2f}  →  Painleve-FREE")
print(f"eta = B*qdot, range: [{eta_true.min():.2f}, {eta_true.max():.2f}]")
print(f"Noise stds — qddot: {qddot_noise_std:.4e}  q: {q_noise_std:.4e}")
print("Initial state x0 (5D):", np.array(x0_id[:, 0]))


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

from codyna.estimators.square_root_kalman import SquareRootKalmanFilterSmoother
from codyna.estimators.square_root_kalman_nonlinear_meas import (
    SquareRootKalmanFilterSmootherNonlinearMeas,
)
from codyna.library.builder import ComponentLibrary
from codyna.model.decoder import Decoder
from codyna.model.inferrer import InferenceModel, PredictionResult
from codyna.model.mapper import MappingModel
from codyna.utils import aggregate_runs, metrics, plot_mapper_posterior, plot_posterior


y_meas_id = np.column_stack([qddot_meas, tau_meas])
y_train_id = jnp.array(y_meas_id[:train_idx], dtype=jnp.float64)

R_qddot = float(10 * max(qddot_noise_std, 1e-6) ** 2)
R_tau = 1e-8


def h_id(x_state):
    qdot = x_state[1, 0]
    qddot = x_state[2, 0]
    eta = x_state[3, 0]
    tau_model = A * qddot + eta + mu * jnp.abs(C * qddot + D) * jnp.sign(qdot)
    return jnp.array([qddot, tau_model], dtype=x_state.dtype)


R_id = jnp.diag(jnp.array([R_qddot, R_tau], dtype=jnp.float64))

x0_id = jnp.array(truth_id[0], dtype=jnp.float64).reshape(4, 1)
P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-15

kf_id = SquareRootKalmanFilterSmootherNonlinearMeas()
lib_id = ComponentLibrary.from_regularities(
    regularities=[2, 0], dt=dt, component_type="matern"
)
dec_id = Decoder(kf=kf_id, library=lib_id, H=None, h=h_id, R=R_id)
mdl_id = InferenceModel(rng_seed=seed, decoder=dec_id, rank=8)

tau_clean_check = (
    A * x_true[:, 2]
    + eta_true
    + mu * np.abs(C * x_true[:, 2] + D) * np.sign(x_true[:, 1])
)
tau_err = tau_meas - tau_clean_check
print(
    f"Nonlinear h tau residual on clean states: mean={tau_err.mean():.4f}  std={tau_err.std():.4f}"
)
print(f"R_qddot={R_qddot:.4e}  R_tau={R_tau:.4e}")
print(
    "Using nonlinear h_id with regularities=[2, 0] and 4D state [q, qdot, qddot, eta]"
)


param_samples_id, losses_id = mdl_id.train(
    observations=y_train_id[jnp.newaxis, :, :],
    x0=x0_id[jnp.newaxis, ...],
    P0=P0_id[jnp.newaxis, ...] * 1e-15,
    iterations=1500,
)

import matplotlib.pyplot as plt

plt.figure(figsize=(8, 3))
plt.plot(losses_id)
plt.xlabel("Iteration")
plt.ylabel("ELBO loss")
plt.title("Training loss")
plt.tight_layout()
plt.show()


result_id = mdl_id.infer(
    observations=y_meas_id[None, :, :],
    posterior_params=param_samples_id,
    x0=x0_id[jnp.newaxis, ...],
    P0=P0_id[jnp.newaxis, ...] * 1e-15,
    smooth=True,
)

result_id_4 = PredictionResult(
    mean=np.array(result_id.mean)[..., :4],
    samples=np.array(result_id.samples)[..., :4],
    cov=np.array(result_id.cov)[..., :4, :4],
)

plot_posterior(
    result_id_4,
    truth_id,
    title=r"Dupont SDOF Identification: $\eta = B\dot{q}$ (Painlevé-free)",
    subplot_titles=[r"$q$", r"$\dot{q}$", r"$\ddot{q}$", r"$\eta = B\dot{q}$"],
)

m = metrics(result_id_4, truth_id)
print("\nIdentification metrics:")
for k, v in m.items():
    if isinstance(v, list):
        print(f"  {k}: {[f'{x:.4f}' for x in v]}")
    else:
        print(f"  {k}: {v:.4f}")


mapper = MappingModel(
    state_indices=[0, 1],
    eta_index=3,
    use_kernel_basis=True,
    degree=2,
    k_target=1,
    epochs=15000,
    warmup_epochs=5000,
    lr=1e-3,
    lr_lam=1e-5,
    lam_init=1e-3,
    lam_max=0.05,
    train_threshold=0.3,
    eval_threshold=0.3,
    prior_sigma0=50.0,
)

mapper_result = mapper.fit(result_id_4, per_partition=False)[0]

print("Active terms :", mapper_result.active_names)
print("Weights      :", mapper_result.active_weights)
print("Variances    :", mapper_result.active_variances)

plot_mapper_posterior(
    mapper_result=mapper_result,
    X_state=np.array(result_id_4.mean),
    true_eta=eta_true,
    title=r"Dupont Mapper: $\eta = B\dot{q}$",
)

mean_s = np.array(result_id_4.mean.squeeze())
eta_pred, eta_var = mapper_result.predict(mean_s)

rmse_tr = np.sqrt(np.mean((eta_pred[:train_idx] - eta_true[:train_idx]) ** 2))
rmse_te = np.sqrt(np.mean((eta_pred[train_idx:] - eta_true[train_idx:]) ** 2))
print(f"\nMapper RMSE | Train: {rmse_tr:.4f}  Test: {rmse_te:.4f}")


import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

prog_truth_keep = np.column_stack(
    [
        df["prog_q"].to_numpy(),
        df["prog_qdot"].to_numpy(),
        df["prog_qddot"].to_numpy(),
        df["prog_eta"].to_numpy(),
    ]
)
prog_tau_keep = df["prog_tau"].to_numpy()
prog_tau_keep_interp = interp1d(
    t_vec,
    prog_tau_keep,
    kind="cubic",
    fill_value="extrapolate",
    bounds_error=False,
    assume_sorted=True,
)


def sliding_candidates_keep(qdot, tau_t, eta_t, s):
    out = []

    denom_pos = A + mu * C * s
    if abs(denom_pos) > 1e-12:
        a_pos = (tau_t - eta_t - mu * D * s) / denom_pos
        if C * a_pos + D >= -1e-10:
            out.append(float(a_pos))

    denom_neg = A - mu * C * s
    if abs(denom_neg) > 1e-12:
        a_neg = (tau_t - eta_t + mu * D * s) / denom_neg
        if C * a_neg + D <= 1e-10:
            out.append(float(a_neg))

    uniq = []
    for a in out:
        if not any(abs(a - b) < 1e-8 for b in uniq):
            uniq.append(a)
    return uniq


def solve_dupont_accel_keep(qdot, tau_t, eta_t, previous_a=0.0, previous_s=1.0):
    eps_v = 1e-7
    net_force = tau_t - eta_t
    static_capacity = mu * abs(D)

    if abs(qdot) < eps_v and abs(net_force) <= static_capacity:
        return 0.0, 0.0

    if qdot > eps_v:
        s0 = 1.0
    elif qdot < -eps_v:
        s0 = -1.0
    else:
        s0 = previous_s if previous_s != 0.0 else (1.0 if net_force >= 0.0 else -1.0)

    cand = sliding_candidates_keep(qdot, tau_t, eta_t, s0)
    if not cand:
        s0 = -s0
        cand = sliding_candidates_keep(qdot, tau_t, eta_t, s0)

    if not cand:
        return float(-D / C), s0

    a = min(cand, key=lambda z: abs(z - previous_a))
    return float(a), s0


q_roll_keep = np.zeros(N, dtype=np.float64)
qdot_roll_keep = np.zeros(N, dtype=np.float64)
qddot_roll_keep = np.zeros(N, dtype=np.float64)
eta_roll_keep = np.zeros(N, dtype=np.float64)
branch_s_roll_keep = np.ones(N, dtype=np.float64)

q_roll_keep[0] = prog_truth_keep[0, 0]
qdot_roll_keep[0] = prog_truth_keep[0, 1]
prev_a_keep = 0.0
prev_s_keep = 1.0


def tau_keep_at(time):
    return float(prog_tau_keep_interp(time))


def eta_mapper_keep(q_, qdot_):
    state = np.array([q_, qdot_, 0.0, 0.0], dtype=np.float64)
    eta_mean, eta_var = mapper_result.predict(state)
    return float(eta_mean), float(max(eta_var, 1e-12))


def rhs_keep(time, q_, qdot_, previous_a, previous_s):
    eta_, _ = eta_mapper_keep(q_, qdot_)
    a_, s_ = solve_dupont_accel_keep(
        qdot_, tau_keep_at(time), eta_, previous_a, previous_s
    )
    if s_ == 0.0:
        return np.array([0.0, 0.0], dtype=np.float64), a_, s_
    return np.array([qdot_, a_], dtype=np.float64), a_, s_


for k in range(N - 1):
    tk = float(t_vec[k])
    qv = np.array([q_roll_keep[k], qdot_roll_keep[k]], dtype=np.float64)

    k1, a1, s1 = rhs_keep(tk, qv[0], qv[1], prev_a_keep, prev_s_keep)
    k2, a2, s2 = rhs_keep(tk + dt / 2, *(qv + dt * k1 / 2), a1, s1)
    k3, a3, s3 = rhs_keep(tk + dt / 2, *(qv + dt * k2 / 2), a2, s2)
    k4, a4, s4 = rhs_keep(tk + dt, *(qv + dt * k3), a3, s3)

    qv_next = qv + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    q_roll_keep[k + 1] = qv_next[0]
    qdot_roll_keep[k + 1] = qv_next[1]

    eta_next, _ = eta_mapper_keep(q_roll_keep[k + 1], qdot_roll_keep[k + 1])
    a_next, s_next = solve_dupont_accel_keep(
        qdot_roll_keep[k + 1],
        float(prog_tau_keep[k + 1]),
        eta_next,
        a4,
        s4,
    )
    if s_next == 0.0:
        qdot_roll_keep[k + 1] = 0.0
        eta_next, _ = eta_mapper_keep(q_roll_keep[k + 1], qdot_roll_keep[k + 1])

    qddot_roll_keep[k + 1] = a_next
    eta_roll_keep[k + 1] = eta_next
    branch_s_roll_keep[k + 1] = s_next
    prev_a_keep = a_next
    prev_s_keep = s_next

qddot_roll_keep[0], branch_s_roll_keep[0] = solve_dupont_accel_keep(
    qdot_roll_keep[0],
    float(prog_tau_keep[0]),
    eta_mapper_keep(q_roll_keep[0], qdot_roll_keep[0])[0],
)
eta_roll_keep[0], _ = eta_mapper_keep(q_roll_keep[0], qdot_roll_keep[0])

prog_roll_keep = np.column_stack(
    [
        q_roll_keep,
        qdot_roll_keep,
        qddot_roll_keep,
        eta_roll_keep,
    ]
)

fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
for ax, name, pred, true in zip(
    axes,
    [r"$q$", r"$\dot q$", r"$\ddot q$", r"$\eta$"],
    [q_roll_keep, qdot_roll_keep, qddot_roll_keep, eta_roll_keep],
    prog_truth_keep.T,
):
    ax.plot(t_vec, pred, color="tab:red", lw=1.8, label="live rollout")
    ax.plot(t_vec, true, "k:", lw=2.0, label="truth")
    ax.set_ylabel(name)
    ax.grid(alpha=0.25)
axes[-1].set_xlabel("t")
axes[0].legend(loc="best")
fig.suptitle("Dupont prognosis: live learned-mapper rollout measurements")
fig.tight_layout()
plt.show()

print("Raw learned-mapper rollout RMSE before KF:")
for name, pred, true in [
    ("q", q_roll_keep, prog_truth_keep[:, 0]),
    ("qdot", qdot_roll_keep, prog_truth_keep[:, 1]),
    ("qddot", qddot_roll_keep, prog_truth_keep[:, 2]),
    ("eta", eta_roll_keep, prog_truth_keep[:, 3]),
]:
    print(f"  {name:<5}: {np.sqrt(np.mean((pred - true) ** 2)):.6f}")


import os
import subprocess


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


_IN_COLAB = "google.colab" in sys.modules or os.path.exists("/content")
_HAS_GPU = _has_nvidia_gpu()
if _HAS_GPU:
    os.environ["JAX_PLATFORMS"] = "cuda"
else:
    os.environ.pop("JAX_PLATFORMS", None)
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")


def _require_jax_gpu_if_colab():
    import jax

    devices = jax.devices()
    has_jax_gpu = any(getattr(device, "platform", None) == "gpu" for device in devices)
    if _IN_COLAB and not has_jax_gpu:
        raise RuntimeError(
            f"Colab GPU runtime required for this prognosis runner, but JAX devices are: {devices}. "
            "Use Runtime > Change runtime type > GPU, then restart and rerun the bootstrap."
        )
    if not has_jax_gpu:
        print(f"No JAX GPU detected; running on available local backend: {devices}")
    else:
        print("JAX GPU devices:", devices)
    return devices


_JAX_DEVICES = _require_jax_gpu_if_colab()


y_meas_prog_keep = jnp.array(prog_roll_keep, dtype=jnp.float64)
H_prog_keep = jnp.eye(4, dtype=jnp.float64)
R_prog_keep = jnp.diag(jnp.array([1e-12, 1e-12, 1e-12, 1e-12], dtype=jnp.float64))

x0_prog_keep = jnp.array(prog_roll_keep[0], dtype=jnp.float64).reshape(4, 1)
P0_prog_keep = jnp.diag(jnp.array([1e-2, 1e-2, 1e-2, 1e-2], dtype=jnp.float64))

kf_prog_keep = SquareRootKalmanFilterSmoother()
lib_prog_keep = ComponentLibrary.from_regularities(
    regularities=[2, 0], dt=dt, component_type="matern"
)
dec_prog_keep = Decoder(
    kf=kf_prog_keep,
    library=lib_prog_keep,
    H=H_prog_keep,
    h=None,
    R=R_prog_keep,
)
mdl_prog_keep = InferenceModel(rng_seed=seed, decoder=dec_prog_keep, rank=8)

param_samples_prog_keep, losses_prog_keep = mdl_prog_keep.train(
    observations=y_meas_prog_keep[jnp.newaxis, :, :],
    x0=x0_prog_keep[jnp.newaxis, ...],
    P0=P0_prog_keep[jnp.newaxis, ...],
    iterations=500,
)

plt.figure(figsize=(8, 3))
plt.plot(losses_prog_keep)
plt.xlabel("Iteration")
plt.ylabel("ELBO loss")
plt.title("Prognosis training loss: live rollout measurements")
plt.tight_layout()
plt.show()

result_prog_keep = mdl_prog_keep.infer(
    observations=y_meas_prog_keep[jnp.newaxis, :, :],
    posterior_params=param_samples_prog_keep,
    x0=x0_prog_keep[jnp.newaxis, ...],
    P0=P0_prog_keep[jnp.newaxis, ...],
    smooth=True,
)

result_prog_keep_4 = PredictionResult(
    mean=np.array(result_prog_keep.mean)[..., :4],
    samples=np.array(result_prog_keep.samples)[..., :4],
    cov=np.array(result_prog_keep.cov)[..., :4, :4],
)

plot_posterior(
    result_prog_keep_4,
    prog_truth_keep,
    title="Dupont prognosis: trained CoDyna/KF on live rollout measurements",
    subplot_titles=[r"$q$", r"$\dot{q}$", r"$\ddot{q}$", r"$\eta$"],
)

mean_prog_keep = np.array(result_prog_keep_4.mean).squeeze()
max_abs_vs_rollout_keep = np.max(np.abs(mean_prog_keep - prog_roll_keep))
rmse_vs_rollout_keep = np.sqrt(np.mean((mean_prog_keep - prog_roll_keep) ** 2))
print(
    "\nTrained KF vs rollout measurements: "
    f"max_abs={max_abs_vs_rollout_keep:.4e}  rmse={rmse_vs_rollout_keep:.4e}"
)

prog_keep_metrics = metrics(result_prog_keep_4, prog_truth_keep)
print("\nPrognosis metrics -- trained KF on live rollout measurements:")
for k, v in prog_keep_metrics.items():
    if isinstance(v, list):
        print(f"  {k}: {[f'{x:.4f}' for x in v]}")
    else:
        print(f"  {k}: {v:.4f}")
