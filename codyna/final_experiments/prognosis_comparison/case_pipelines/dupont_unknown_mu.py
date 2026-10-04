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
B = 2.0  # damping coefficient: eta_visc = B*qdot
C = 0.3  # contact geometry coupling
D = 2.0  # contact geometry offset
mu_true = 0.5  # true friction coefficient, hidden from identification
mu = np.nan  # overwritten by learned_mu after the embedded mapper fit

t_vec = df["t"].to_numpy()
dt = float(t_vec[1] - t_vec[0])
N = len(t_vec)
T = N * dt
train_idx = int((0.8 * T) / dt)

x_true = np.column_stack([df["id_q"], df["id_qdot"], df["id_qddot"]])
eta_true = df["id_eta"].to_numpy()  # residual viscous force = B*qdot
friction_basis_true = np.abs(C * x_true[:, 2] + D) * np.sign(x_true[:, 1])
eta_total_true = eta_true + mu_true * friction_basis_true
truth_id = np.column_stack([x_true, eta_total_true])
truth_id_residual = np.column_stack([x_true, eta_true])

qddot_meas = df["id_qddot_meas"].to_numpy()
tau_meas = df["id_tau_meas"].to_numpy()
q_meas = df["id_q_meas"].to_numpy()
qdot_meas = df["id_qdot_meas"].to_numpy()

x0_id = jnp.array(truth_id[0], dtype=jnp.float64).reshape(4, 1)
P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-10

qddot_noise_std = float(np.std(qddot_meas - x_true[:, 2]))
q_noise_std = float(np.std(q_meas - x_true[:, 0]))
eta_total_obs_check = tau_meas - A * qddot_meas
eta_total_err = eta_total_obs_check - eta_total_true

print(f"Dataset loaded: {CSV_PATH}  ({N} timesteps, dt={dt}s, T={T}s)")
print(f"true mu={mu_true} < A/C={A / C:.2f}  -> Painleve-free")
print(f"residual eta = B*qdot, range: [{eta_true.min():.2f}, {eta_true.max():.2f}]")
print(f"total eta range: [{eta_total_true.min():.2f}, {eta_total_true.max():.2f}]")
print(f"Noise stds -- qddot: {qddot_noise_std:.4e}  q: {q_noise_std:.4e}")
print(
    f"eta_total observation residual: mean={eta_total_err.mean():.4e} std={eta_total_err.std():.4e}"
)
print("Initial state x0 (4D):", np.array(x0_id[:, 0]))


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


y_meas_id = np.column_stack([qddot_meas, tau_meas - A * qddot_meas])
y_train_id = jnp.array(y_meas_id[:train_idx], dtype=jnp.float64)

R_qddot = float(10 * max(qddot_noise_std, 1e-6) ** 2)
R_eta_total = float(A**2 * qddot_noise_std**2 + 1e-8)

H_id = jnp.array(
    [
        [0.0, 0.0, 1.0, 0.0],  # qddot     -> state[2]
        [0.0, 0.0, 0.0, 1.0],  # eta_total -> state[3]
    ],
    dtype=jnp.float64,
)
R_id = jnp.diag(jnp.array([R_qddot, R_eta_total], dtype=jnp.float64))

x0_id = jnp.array(truth_id[0], dtype=jnp.float64).reshape(4, 1)
P0_id = jnp.eye(4, dtype=jnp.float64) * 1e-15


def dupont_phi_fn(z):
    z = jnp.asarray(z)
    qdot = z[..., 1]
    qddot = z[..., 2]
    basis = jnp.abs(C * qddot + D) * jnp.sign(qdot)
    return basis[..., None]


kf_id = SquareRootKalmanFilterSmoother()
lib_id = ComponentLibrary.from_regularities(
    regularities=[2, 0], dt=dt, component_type="matern"
)
dec_id = Decoder(kf=kf_id, library=lib_id, H=H_id, h=None, R=R_id)
mdl_id = InferenceModel(rng_seed=seed, decoder=dec_id, rank=8)

print(f"R_qddot={R_qddot:.4e}  R_eta_total={R_eta_total:.4e}")
print("Standard SVI identifies eta_total; partitioned mapper fits mu after inference.")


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
plt.title("Training loss: embedded mapper learns friction coefficient")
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
    title=r"Dupont SDOF Identification: latent total force $\eta_{tot}$ with unknown $\mu$",
    subplot_titles=[r"$q$", r"$\dot q$", r"$\ddot q$", r"$\eta_{tot}$"],
)

m = metrics(result_id_4, truth_id)
print("\nIdentification metrics against total latent force:")
for k, v in m.items():
    if isinstance(v, list):
        print(f"  {k}: {[f'{x:.4f}' for x in v]}")
    else:
        print(f"  {k}: {v:.4f}")

mapper_id = MappingModel(
    state_indices=[1],  # qdot for residual viscous term B*qdot
    eta_index=3,
    use_kernel_basis=False,
    degree=1,
    min_degree=1,
    k_target=1,
    epochs=2500,
    warmup_epochs=600,
    lr=1e-3,
    lr_lam=1e-5,
    lam_init=1e-3,
    lam_max=0.05,
    train_threshold=0.3,
    eval_threshold=0.25,
    prior_sigma0=50.0,
    show_progress=True,
)

mapper_results = mapper_id.fit_partitioned(
    result_id_4,
    phi_fn=dupont_phi_fn,
    mu0=jnp.array([0.0], dtype=jnp.float64),
    phi_names=["dupont_friction_basis"],
)
mapper_result = mapper_results[0]

learned_mu = float(np.asarray(mapper_result.known_mu).reshape(-1)[0])
known_cov = mapper_result.mapper.result.coef_cov[
    : mapper_result.known_dim, : mapper_result.known_dim
]
learned_mu_std = float(np.sqrt(np.asarray(known_cov).reshape(1, 1)[0, 0]))
mu = learned_mu  # prognosis cells use `mu`

print(f"\nLearned mu   : {learned_mu:.6f} ± {2.0 * learned_mu_std:.6f} (approx 2 std)")
print(f"True mu      : {mu_true:.6f}")
print(f"Abs error    : {abs(learned_mu - mu_true):.6f}")
print("Residual active terms :", mapper_result.active_names)
print("Residual weights      :", mapper_result.active_weights)
print("Residual variances    :", mapper_result.active_variances)

plot_mapper_posterior(
    mapper_result=mapper_result,
    X_state=np.array(result_id_4.mean),
    true_eta=eta_true,
    title=r"Dupont Embedded Mapper Residual: $\eta_{visc}=B\dot{q}$",
)

mean_s = np.array(result_id_4.mean.squeeze())
eta_pred, eta_var = mapper_result.predict(mean_s)

rmse_tr = np.sqrt(np.mean((eta_pred[:train_idx] - eta_true[:train_idx]) ** 2))
rmse_te = np.sqrt(np.mean((eta_pred[train_idx:] - eta_true[train_idx:]) ** 2))
print(f"\nResidual mapper RMSE | Train: {rmse_tr:.4f}  Test: {rmse_te:.4f}")

eta_total_recon = (
    learned_mu * np.asarray(dupont_phi_fn(jnp.asarray(mean_s))).reshape(-1) + eta_pred
)
eta_total_rmse = np.sqrt(np.mean((eta_total_recon - eta_total_true) ** 2))
print(f"Total force reconstruction RMSE: {eta_total_rmse:.4f}")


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


import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import scienceplots  # noqa: F401
from scipy.linalg import block_diag as scipy_block_diag
from codyna.library.builder import discretize_lti_van_loan
from codyna.model.inferrer import dplr_ut_uq

learned_B = float(
    np.asarray(mapper_result.active_weights, dtype=np.float64).reshape(-1)[0]
)
c_mean_ut = np.array([learned_mu, learned_B], dtype=np.float64)

if mapper_result.joint_coef_cov is not None:
    Sigma_c_ut = np.asarray(mapper_result.joint_coef_cov, dtype=np.float64)
else:
    known_cov_ut = np.asarray(
        mapper_result.mapper.result.coef_cov[
            : mapper_result.known_dim, : mapper_result.known_dim
        ],
        dtype=np.float64,
    ).reshape(mapper_result.known_dim, mapper_result.known_dim)
    active_var_ut = np.asarray(
        mapper_result.active_variances, dtype=np.float64
    ).reshape(-1)
    Sigma_c_ut = scipy_block_diag(known_cov_ut, np.diag(active_var_ut))
Sigma_c_ut = 0.5 * (Sigma_c_ut + Sigma_c_ut.T) + 1e-16 * np.eye(c_mean_ut.size)

print(f"DPLR-UT c_mean = [mu, B] : {c_mean_ut}")
print(f"DPLR-UT Sigma_c diag    : {np.diag(Sigma_c_ut)}")

lmbda0_ut = float(np.mean(np.asarray(param_samples_id["lambda_samples"])[:, 0]))
sigma0_ut = float(np.mean(np.asarray(param_samples_id["sigma_samples"])[:, 0]))
_F0_ut, _L0_ut, _Q0_ut = lib_id.components[0].matrices(
    jnp.float64(lmbda0_ut), jnp.float64(sigma0_ut)
)
_, _Qd0_ut = discretize_lti_van_loan(dt, _F0_ut, _L0_ut, _Q0_ut)
Q_z_ut = np.asarray(_Qd0_ut[:2, :2], dtype=np.float64)

print(f"DPLR-UT Q_z sqrt-diag   : {np.sqrt(np.clip(np.diag(Q_z_ut), 0.0, None))}")


def _dupont_accel_ut(qdot_, tau_, mu_, B_, s_):
    if abs(s_) < 0.5:
        return 0.0
    denom = A + mu_ * C * s_
    if abs(denom) < 1e-12:
        denom = np.sign(denom) * 1e-12 if denom != 0.0 else 1e-12
    return (tau_ - B_ * qdot_ - mu_ * D * s_) / denom


def _dupont_branch_ut(k_, qdot_, tau_, mu_, B_, fallback_s_=None):
    eps_v = 1e-7
    eta_ = B_ * qdot_
    net_force = tau_ - eta_
    static_capacity = mu_ * abs(D)
    if abs(qdot_) < eps_v and abs(net_force) <= static_capacity:
        return 0.0
    if qdot_ > eps_v:
        return 1.0
    if qdot_ < -eps_v:
        return -1.0
    if fallback_s_ is None:
        fallback_s_ = float(
            branch_s_roll_keep[int(np.clip(k_, 0, len(branch_s_roll_keep) - 1))]
        )
    return fallback_s_ if fallback_s_ != 0.0 else (1.0 if net_force >= 0.0 else -1.0)


def _dupont_rhs_ut(time_, z_, c_, k_):
    mu_, B_ = float(c_[0]), float(c_[1])
    tau_ = tau_keep_at(float(time_))
    qdot_ = float(z_[1])
    s_ = _dupont_branch_ut(k_, qdot_, tau_, mu_, B_)
    a_ = _dupont_accel_ut(qdot_, tau_, mu_, B_, s_)
    if abs(s_) < 0.5:
        return np.zeros(2, dtype=np.float64)
    return np.array([qdot_, a_], dtype=np.float64)


def dupont_step_ut(k, z, c):
    z0 = np.asarray(z, dtype=np.float64).reshape(2)
    c0 = np.asarray(c, dtype=np.float64).reshape(2)
    tk = float(t_vec[k])

    k1 = _dupont_rhs_ut(tk, z0, c0, k)
    k2 = _dupont_rhs_ut(tk + dt / 2.0, z0 + dt * k1 / 2.0, c0, k)
    k3 = _dupont_rhs_ut(tk + dt / 2.0, z0 + dt * k2 / 2.0, c0, k)
    k4 = _dupont_rhs_ut(tk + dt, z0 + dt * k3, c0, k)
    return z0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def qddot_ut(k, z, c):
    qdot_ = float(z[1])
    tau_ = float(prog_tau_keep[k])
    mu_, B_ = float(c[0]), float(c[1])
    s_ = _dupont_branch_ut(k, qdot_, tau_, mu_, B_)
    return _dupont_accel_ut(qdot_, tau_, mu_, B_, s_)


def eta_ut(k, z, c):
    return float(c[1]) * float(z[1])


z_mean_ut = np.column_stack([q_roll_keep, qdot_roll_keep])
uq_ut = dplr_ut_uq(
    trajectory=z_mean_ut,
    step_fn=dupont_step_ut,
    c_mean=c_mean_ut,
    Sigma_c=Sigma_c_ut,
    P0_z=np.zeros((2, 2), dtype=np.float64),
    rank=None,  # explicit default: min(n_aug, 16); here full ordinary UT (n_aug=4)
    alpha=1.0,
    beta=2.0,
    kappa=0.0,
    derived_fns={"qddot": qddot_ut, "eta": eta_ut},
    return_cov_state=True,
)

std_ut = np.column_stack(
    [
        uq_ut["std_state"][:, 0],
        uq_ut["std_state"][:, 1],
        uq_ut["std_derived"]["qddot"],
        uq_ut["std_derived"]["eta"],
    ]
)

print("DPLR-UT final 2-sigma bands:")
for i, name in enumerate(["q", "qdot", "qddot", "eta"]):
    print(f"  {name:<5}: 2-sigma = {2.0 * std_ut[-1, i]:.4f}")

print(f"Final ||P_zc||_F = {np.linalg.norm(uq_ut['cov_cross'][-1]):.4e}")

_col = (5 / 255, 157 / 255, 245 / 255)
_ylabels = [r"$q$ [m]", r"$\dot{q}$ [m/s]", r"$\ddot{q}$ [m/s$^2$]", r"$\eta$ [N]"]
_pred = [q_roll_keep, qdot_roll_keep, qddot_roll_keep, eta_roll_keep]
_truth = list(prog_truth_keep.T)

with plt.style.context(["science", "ieee"]):
    plt.rcParams.update({"text.usetex": False, "axes.unicode_minus": False})
    plt.rcParams["mathtext.fontset"] = "cm"
    plt.rcParams["font.family"] = "serif"

    fig, axes = plt.subplots(2, 2, figsize=(9, 3.5), sharex=True)
    axes_flat = axes.flatten()

    for i, ax in enumerate(axes_flat):
        ax.fill_between(
            t_vec,
            _pred[i] - 2.0 * std_ut[:, i],
            _pred[i] + 2.0 * std_ut[:, i],
            color=_col,
            alpha=0.25,
            linewidth=0,
            label=r"$\pm 2\sigma$" if i == 0 else None,
        )
        ax.plot(t_vec, _pred[i], color="red", lw=1.2, label="Pred" if i == 0 else None)
        ax.plot(t_vec, _truth[i], "k--", lw=0.9, label="Truth" if i == 0 else None)
        ax.set_ylabel(_ylabels[i], fontsize=8)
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
    plt.savefig("dupont_prognosis_science_uq_dplr_ut.pdf", bbox_inches="tight", dpi=300)
    plt.show()
