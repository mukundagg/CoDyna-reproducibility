import dataclasses
from dataclasses import dataclass
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import optax
import optuna
import scipy.linalg as sla
import scipy.special as sps
from jax.tree_util import register_pytree_node_class
from numpyro.infer import SVI, Predictive, Trace_ELBO
from numpyro.infer.autoguide import AutoLowRankMultivariateNormal, init_to_median
from numpyro.infer.initialization import init_to_sample
from numpyro.optim import optax_to_numpyro
from optuna.samplers import TPESampler
from tqdm.auto import tqdm

from codyna.library.builder import discretize_lti_van_loan

# High-precision float64 for matrix stability
jax.config.update("jax_enable_x64", True)
numpyro.enable_x64()


@dataclass
class PredictionResult:
    """Consolidated trajectory and uncertainty across all time steps."""

    mean: np.ndarray  # (Partitions, Time, Dim_per_Patch)
    samples: Optional[np.ndarray] = None  # (n_samples, Partitions, Time, Dim_per_Patch)
    cov: Optional[np.ndarray] = None  # (Partitions, Time, Dim_per_Patch, Dim_per_Patch)


@register_pytree_node_class
@dataclass
class InferenceModel:
    decoder: Any  # Unified Square Root KF engine

    lasso_coeff: float = 0.01
    rank: int = 8
    independent: bool = True
    rng_seed: int = 42
    lkj_eta: float = 4.0

    # Priors
    log_lambda_mean: float = 0.0
    log_lambda_std: float = 2.0
    log_sigma_mean: float = 0.0
    log_sigma_std: float = 2.0
    log_lambda_mean_vec: Optional[jnp.ndarray] = None
    log_lambda_std_vec: Optional[jnp.ndarray] = None
    log_sigma_mean_vec: Optional[jnp.ndarray] = None
    log_sigma_std_vec: Optional[jnp.ndarray] = None

    num_partitions: int = 1
    x0: Optional[jnp.ndarray] = None
    P0: Optional[jnp.ndarray] = None

    # When True, decoder.spatial_forward() is used instead of vmap over partitions.
    # Requires decoder.kf to be a SpatialKalmanFilterSmoother.
    spatial: bool = False

    # NEW: Learnable Measurement Coefficients
    learnable_measurement_coeffs: Optional[List[List[Tuple[int, int]]]] = None
    h_coeff_mean: float = 0.0
    h_coeff_std: float = 2.0
    h_coeff_dist: str = "normal"  # "normal" or "laplace"

    # Fixed corr_factor: if set, skips sampling L_rho and uses this value directly.
    # Pass jnp.median(pp["corr_factor_samples"], axis=0) from an identification run.
    fixed_corr_factor: Optional[jnp.ndarray] = None

    # Optional integrated mapper/coefficient-learning outer loop. When disabled,
    # train/infer follow the legacy SVI path exactly.
    mapper_enabled: bool = False
    mapper_model: Optional[Any] = None
    mapper_phi_fn: Optional[Any] = None
    mapper_phi_names: Optional[List[str]] = None
    mapper_mu0: Optional[jnp.ndarray] = None
    mapper_mu_prior_sigma: float = 10.0
    mapper_mackay_update: bool = False
    mapper_outer_iters: int = 4
    mapper_inner_iterations: Optional[int] = None
    mapper_convergence_tol: float = 1e-4
    mapper_per_partition: bool = False
    mapper_inject_channel: Optional[Any] = None
    mapper_R_base: Optional[jnp.ndarray] = None
    mapper_warmstart_hyperparams: bool = True

    def tree_flatten(self):
        # FIX: Track JAX arrays as children to avoid losing them during JIT or Optuna duplication
        children = (
            self.decoder,
            self._l_mean,
            self._l_std,
            self._s_mean,
            self._s_std,
            self.x0,
            self.P0,
            self.log_lambda_mean_vec,
            self.log_lambda_std_vec,
            self.log_sigma_mean_vec,
            self.log_sigma_std_vec,
            self.fixed_corr_factor,
        )

        # JAX requires aux_data to be perfectly hashable. Lists are not hashable.
        safe_h_coeffs = None
        if self.learnable_measurement_coeffs is not None:
            safe_h_coeffs = tuple(
                tuple(tuple(idx) for idx in sublist)
                for sublist in self.learnable_measurement_coeffs
            )

        aux_data = {
            "lasso_coeff": self.lasso_coeff,
            "rank": self.rank,
            "independent": self.independent,
            "rng_seed": self.rng_seed,
            "lkj_eta": self.lkj_eta,
            "num_partitions": self.num_partitions,
            "log_lambda_mean": self.log_lambda_mean,
            "log_lambda_std": self.log_lambda_std,
            "log_sigma_mean": self.log_sigma_mean,
            "log_sigma_std": self.log_sigma_std,
            "spatial": self.spatial,
            "learnable_measurement_coeffs": safe_h_coeffs,
            "h_coeff_mean": self.h_coeff_mean,
            "h_coeff_std": self.h_coeff_std,
            "h_coeff_dist": self.h_coeff_dist,
            "mapper_enabled": False,
        }
        return (children, aux_data)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            decoder,
            lm,
            ls,
            sm,
            ss,
            x0,
            P0,
            lm_vec,
            ls_vec,
            sm_vec,
            ss_vec,
            fixed_corr_factor,
        ) = children

        # FIX: Temporarily inject the vecs so __post_init__ behaves correctly
        aux_data["log_lambda_mean_vec"] = lm_vec
        aux_data["log_lambda_std_vec"] = ls_vec
        aux_data["log_sigma_mean_vec"] = sm_vec
        aux_data["log_sigma_std_vec"] = ss_vec

        obj = cls(decoder=decoder, **aux_data)
        obj._l_mean, obj._l_std, obj._s_mean, obj._s_std = lm, ls, sm, ss
        obj.x0, obj.P0 = x0, P0
        obj.fixed_corr_factor = fixed_corr_factor
        return obj

    def __post_init__(self):
        num_components = len(self.decoder.library.components)
        self.time_step = float(self.decoder.library.dt)

        self._l_mean = (
            jnp.asarray(self.log_lambda_mean_vec, dtype=jnp.float64)
            if self.log_lambda_mean_vec is not None
            else jnp.full((num_components,), self.log_lambda_mean, dtype=jnp.float64)
        )
        self._l_std = (
            jnp.asarray(self.log_lambda_std_vec, dtype=jnp.float64)
            if self.log_lambda_std_vec is not None
            else jnp.full((num_components,), self.log_lambda_std, dtype=jnp.float64)
        )
        self._s_mean = (
            jnp.asarray(self.log_sigma_mean_vec, dtype=jnp.float64)
            if self.log_sigma_mean_vec is not None
            else jnp.full((num_components,), self.log_sigma_mean, dtype=jnp.float64)
        )
        self._s_std = (
            jnp.asarray(self.log_sigma_std_vec, dtype=jnp.float64)
            if self.log_sigma_std_vec is not None
            else jnp.full((num_components,), self.log_sigma_std, dtype=jnp.float64)
        )

        self.master_key = jax.random.PRNGKey(self.rng_seed)
        _init_loc_fn = (
            init_to_median
            # init_to_sample
            if self.learnable_measurement_coeffs is not None
            else init_to_median
        )
        self.guide = AutoLowRankMultivariateNormal(
            self.model_fn, rank=self.rank, init_loc_fn=_init_loc_fn
        )

        # Build H_mask and H_base for learnable coefficients
        self._H_mask = None
        self._H_base = self.decoder.H

        if self.learnable_measurement_coeffs is not None:
            if self.decoder.H is None:
                raise ValueError(
                    "learnable_measurement_coeffs requires a linear measurement matrix H."
                )
            num_h_coeffs = len(self.learnable_measurement_coeffs)
            M, N = self.decoder.H.shape

            # Using standard numpy for initialization before wrapping in JAX
            H_mask = np.zeros((num_h_coeffs, M, N), dtype=np.float64)
            H_base = np.array(self.decoder.H, dtype=np.float64)

            for i, coeff_locs in enumerate(self.learnable_measurement_coeffs):
                for row, col in coeff_locs:
                    H_mask[i, row, col] = 1.0
                    H_base[row, col] = 0.0  # Zero out the base!

            self._H_mask = jnp.asarray(H_mask)
            self._H_base = jnp.asarray(H_base)

        self._inference_engine = jax.jit(
            self._rollout_logic,
            static_argnames=["skip_first_step", "use_smoother"],
        )

    def model_fn(
        self,
        observations: jnp.ndarray,
        controls=None,
        skip_likelihood: bool = False,
        x0=None,
        P0=None,
        skip_first_predict: bool = False,
    ):
        num_components = len(self.decoder.library.components)
        with numpyro.plate("components", num_components):
            log_l = numpyro.sample("log_lmbdas", dist.Normal(self._l_mean, self._l_std))
            log_s = numpyro.sample("log_sigmas", dist.Normal(self._s_mean, self._s_std))

        if self.independent:
            corr_L = jnp.eye(num_components, dtype=jnp.float64)
        elif self.fixed_corr_factor is not None:
            corr_L = numpyro.deterministic("corr_factor", self.fixed_corr_factor)
        else:
            corr_L = numpyro.sample(
                "corr_factor", dist.LKJCholesky(num_components, self.lkj_eta)
            )
        lmbdas, sigmas = jnp.exp(log_l), jnp.exp(log_s) + self.decoder.jitter

        # Sample H coeffs and reconstruct H_eff
        H_eff = None
        if self._H_mask is not None:
            num_h_coeffs = self._H_mask.shape[0]
            with numpyro.plate("h_coeff_plate", num_h_coeffs):
                _h_dist = (
                    dist.Laplace(self.h_coeff_mean, self.h_coeff_std)
                    if self.h_coeff_dist == "laplace"
                    else (
                        dist.LogNormal(self.h_coeff_mean, self.h_coeff_std)
                        if self.h_coeff_dist == "lognormal"
                        else dist.Normal(self.h_coeff_mean, self.h_coeff_std)
                    )
                )
                h_vals = numpyro.sample("h_coeffs", _h_dist)
            H_eff = self._H_base + jnp.tensordot(h_vals, self._H_mask, axes=1)

        if not skip_likelihood:
            if self.spatial:
                # Spatial path: all N_x partitions processed together
                out = self.decoder.spatial_forward_nll(
                    y_all=observations,
                    lmbdas=lmbdas,
                    sigmas=sigmas,
                    cholesky_noise_factor=corr_L,
                    H_eff=H_eff,  # Passed through!
                    x0_all=x0,
                    P0_all=P0,
                    dt=self.time_step,
                    run_smoother=False,
                )
                total_nll = out["nll"] * observations.shape[1]
            else:

                def single_partition_forward(obs, x0_p, P0_p, u_p):
                    return self.decoder.forward_nll(
                        y=obs,
                        lmbdas=lmbdas,
                        sigmas=sigmas,
                        cholesky_noise_factor=corr_L,
                        H_eff=H_eff,  # Passed through!
                        x0=x0_p,
                        P0=P0_p,
                        dt=self.time_step,
                        u=u_p,
                        skip_first_predict=skip_first_predict,
                    )

                vmap_axes = (
                    0,
                    0 if x0 is not None else None,
                    0 if P0 is not None else None,
                    0 if controls is not None else None,
                )

                out = jax.vmap(single_partition_forward, in_axes=vmap_axes)(
                    observations, x0, P0, controls
                )

                total_nll = jnp.sum(out["nll"]) * observations.shape[1]

            # FIX: Handle NaNs natively without poisoning JAX gradients
            safe_nll = jnp.nan_to_num(total_nll, nan=1e10, posinf=1e10, neginf=-1e10)
            numpyro.factor("nll", -safe_nll)

            if (not self.independent) and (self.lasso_coeff > 0):
                off_diag = (corr_L @ corr_L.T) - jnp.eye(num_components)
                smooth_abs = jnp.sqrt(jnp.square(off_diag) + 1e-6)
                numpyro.factor("corr_l1", -self.lasso_coeff * 0.5 * jnp.sum(smooth_abs))

    def train(
        self,
        observations: jnp.ndarray,
        iterations: int = 2000,
        learning_rate: float = 1e-2,
        clip_norm: float = 10.0,
        elbo_particles: int = 1,
        posterior_samples: int = 500,
        **model_kwargs,
    ):
        if self.mapper_enabled:
            return self._train_with_mapper_outer_loop(
                observations=observations,
                iterations=iterations,
                learning_rate=learning_rate,
                clip_norm=clip_norm,
                elbo_particles=elbo_particles,
                posterior_samples=posterior_samples,
                **model_kwargs,
            )

        return self._train_svi_once(
            observations=observations,
            iterations=iterations,
            learning_rate=learning_rate,
            clip_norm=clip_norm,
            elbo_particles=elbo_particles,
            posterior_samples=posterior_samples,
            **model_kwargs,
        )

    def _with_mapper_injection(self, injection_fn):
        kf = self.decoder.kf
        if self.spatial and hasattr(kf, "spatial_injection_fn"):

            def spatial_injection(y_t, x_pred, third, t=None):
                actual_t = third if t is None else t
                return injection_fn(y_t, x_pred, actual_t, None)

            new_kf = dataclasses.replace(kf, spatial_injection_fn=spatial_injection)
        elif hasattr(kf, "measurement_injection_fn"):
            new_kf = dataclasses.replace(kf, measurement_injection_fn=injection_fn)
        else:
            raise ValueError(
                "The configured Kalman estimator does not support mapper injection."
            )
        new_decoder = dataclasses.replace(self.decoder, kf=new_kf)
        return dataclasses.replace(self, decoder=new_decoder, mapper_enabled=False)

    def _train_with_mapper_outer_loop(
        self,
        observations: jnp.ndarray,
        iterations: int = 2000,
        learning_rate: float = 1e-2,
        clip_norm: float = 10.0,
        elbo_particles: int = 1,
        posterior_samples: int = 500,
        **model_kwargs,
    ):
        if self.mapper_model is None:
            raise ValueError("mapper_enabled=True requires mapper_model.")
        if self.mapper_phi_fn is None:
            raise ValueError("mapper_enabled=True requires mapper_phi_fn.")
        if self.mapper_mu0 is None:
            raise ValueError("mapper_enabled=True requires mapper_mu0.")
        if self.mapper_inject_channel is None:
            raise ValueError("mapper_enabled=True requires mapper_inject_channel.")

        rounds = max(1, int(self.mapper_outer_iters))
        inner_iterations = (
            int(self.mapper_inner_iterations)
            if self.mapper_inner_iterations is not None
            else max(1, iterations // rounds)
        )
        mu0 = np.asarray(self.mapper_mu0, dtype=np.float64).reshape(-1)
        alpha_mu = np.full(
            mu0.shape,
            1.0 / max(float(self.mapper_mu_prior_sigma) ** 2, 1e-12),
            dtype=np.float64,
        )
        current_model = dataclasses.replace(self, mapper_enabled=False)
        mapper_results = None
        history = []
        all_losses = []
        last_support = None
        last_mu = mu0.copy()
        posterior_params = None

        for outer_idx in range(rounds):
            posterior_params, losses = current_model._train_svi_once(
                observations=observations,
                iterations=inner_iterations,
                learning_rate=learning_rate,
                clip_norm=clip_norm,
                elbo_particles=elbo_particles,
                posterior_samples=posterior_samples,
                **model_kwargs,
            )
            all_losses.extend(np.asarray(losses).tolist())

            smooth_result = current_model.infer(
                observations,
                posterior_params,
                x0=model_kwargs.get("x0"),
                P0=model_kwargs.get("P0"),
                controls=model_kwargs.get("controls"),
                n_samples=min(50, posterior_samples),
                smooth=True,
                skip_first_predict=model_kwargs.get("skip_first_predict", False),
            )

            mapper_results = self.mapper_model.fit_partitioned(
                smooth_result,
                phi_fn=self.mapper_phi_fn,
                mu0=last_mu,
                alpha_mu=alpha_mu,
                phi_names=self.mapper_phi_names,
                mackay_update=self.mapper_mackay_update,
                per_partition=self.mapper_per_partition,
            )
            representative = mapper_results[0]
            next_mu = np.asarray(representative.known_mu, dtype=np.float64).reshape(-1)
            support = tuple(
                np.where(np.asarray(representative.active_mask, dtype=bool))[0].tolist()
            )
            mu_delta = float(np.linalg.norm(next_mu - last_mu))

            if self.mapper_mackay_update and representative.alpha_mu_next is not None:
                alpha_mu = np.asarray(
                    representative.alpha_mu_next, dtype=np.float64
                ).reshape(-1)

            R_base = (
                self.mapper_R_base if self.mapper_R_base is not None else self.decoder.R
            )
            if self.mapper_per_partition:
                injection_fn = self.mapper_model.combine_partitioned_injection_fns(
                    mapper_results,
                    self.mapper_phi_fn,
                    self.mapper_inject_channel,
                    R_base,
                )
            else:
                injection_fn = self.mapper_model.get_partitioned_injection_fn(
                    representative,
                    self.mapper_phi_fn,
                    self.mapper_inject_channel,
                    R_base,
                )
            current_model = current_model._with_mapper_injection(injection_fn)

            if self.mapper_warmstart_hyperparams and posterior_params is not None:
                log_l = np.log(
                    np.maximum(np.asarray(posterior_params["lambda_samples"]), 1e-12)
                )
                log_s = np.log(
                    np.maximum(np.asarray(posterior_params["sigma_samples"]), 1e-12)
                )
                current_model = dataclasses.replace(
                    current_model,
                    log_lambda_mean_vec=jnp.asarray(
                        np.median(log_l, axis=0), dtype=jnp.float64
                    ),
                    log_lambda_std_vec=jnp.asarray(
                        np.std(log_l, axis=0).clip(min=0.1), dtype=jnp.float64
                    ),
                    log_sigma_mean_vec=jnp.asarray(
                        np.median(log_s, axis=0), dtype=jnp.float64
                    ),
                    log_sigma_std_vec=jnp.asarray(
                        np.std(log_s, axis=0).clip(min=0.1), dtype=jnp.float64
                    ),
                )

            history.append(
                {
                    "outer_iter": outer_idx + 1,
                    "known_mu": next_mu,
                    "known_Sigma": representative.known_Sigma,
                    "support": support,
                    "active_names": representative.active_names,
                    "active_weights": representative.active_weights,
                    "mu_delta": mu_delta,
                    "alpha_mu": alpha_mu.copy(),
                    "losses": np.asarray(losses),
                }
            )
            print(
                f"mapper outer {outer_idx + 1}: "
                f"mu={tuple(np.round(next_mu, 6).tolist())} "
                f"support={support} delta={mu_delta:.3e}"
            )

            converged = (
                last_support is not None
                and support == last_support
                and mu_delta < float(self.mapper_convergence_tol)
            )
            last_support = support
            last_mu = next_mu
            if converged:
                break

        final_params, final_losses = current_model._train_svi_once(
            observations=observations,
            iterations=inner_iterations,
            learning_rate=learning_rate,
            clip_norm=clip_norm,
            elbo_particles=elbo_particles,
            posterior_samples=posterior_samples,
            **model_kwargs,
        )
        all_losses.extend(np.asarray(final_losses).tolist())
        final_params["mapper_results"] = mapper_results
        final_params["mapper_history"] = history
        final_params["mapper_model"] = self.mapper_model
        final_params["mapper_phi_fn"] = self.mapper_phi_fn
        final_params["mapper_inject_channel"] = self.mapper_inject_channel
        final_params["mapper_R_base"] = self.mapper_R_base
        final_params["mapper_per_partition"] = self.mapper_per_partition
        if mapper_results is not None:
            representative = mapper_results[0]
            final_params["mapper_mu"] = representative.known_mu
            final_params["mapper_mu_cov"] = representative.known_Sigma
            final_params["mapper_w_mean"] = representative.mu
            final_params["mapper_w_cov"] = representative.Sigma
        return final_params, np.asarray(all_losses)

    def _train_svi_once(
        self,
        observations: jnp.ndarray,
        iterations: int = 2000,
        learning_rate: float = 1e-2,
        clip_norm: float = 10.0,
        elbo_particles: int = 1,
        posterior_samples: int = 500,
        **model_kwargs,
    ):
        lr_schedule = optax.cosine_decay_schedule(
            init_value=learning_rate, decay_steps=iterations
        )
        optimizer = optax_to_numpyro(
            optax.chain(optax.clip_by_global_norm(clip_norm), optax.adamw(lr_schedule))
        )

        svi = SVI(
            self.model_fn,
            self.guide,
            optimizer,
            loss=Trace_ELBO(num_particles=elbo_particles),
        )
        print("NumPyro SVI: initializing / JIT compiling...", flush=True)
        svi_state = svi.init(self.master_key, observations, **model_kwargs)
        print("NumPyro SVI: starting training iterations.", flush=True)

        @partial(jax.jit, static_argnames=("num_steps",))
        def run_chunk(state, obs, num_steps: int):
            def update_step(carry, _):
                new_state, loss = svi.update(carry, obs, **model_kwargs)
                return new_state, loss

            return jax.lax.scan(update_step, state, xs=None, length=num_steps)

        losses = []
        checkpoint = max(1, iterations // 20)  # 5% of total iterations
        with tqdm(total=iterations, desc="NumPyro SVI (AdamW)") as pbar:
            for start in range(0, iterations, checkpoint):
                chunk_size = min(checkpoint, iterations - start)
                svi_state, chunk_losses = run_chunk(
                    svi_state, observations, num_steps=chunk_size
                )
                chunk_losses_np = np.asarray(jax.device_get(chunk_losses))
                losses.extend(chunk_losses_np.tolist())
                pbar.update(chunk_size)
                pbar.set_postfix_str(
                    f"loss iters {start}-{start + chunk_size} = "
                    f"{float(np.mean(chunk_losses_np)):.4f}"
                )

        params = svi.get_params(svi_state)
        predictive = Predictive(
            self.model_fn,
            guide=self.guide,
            params=params,
            num_samples=posterior_samples,
            return_sites=("log_lmbdas", "log_sigmas", "corr_factor", "h_coeffs"),
        )
        samples = predictive(self.master_key, observations, skip_likelihood=True)

        processed = {
            "lambda_samples": jnp.exp(samples["log_lmbdas"]),
            "sigma_samples": jnp.exp(samples["log_sigmas"]),
        }
        if "corr_factor" in samples:
            processed["corr_factor_samples"] = samples["corr_factor"]
        if "h_coeffs" in samples:
            processed["h_coeffs_samples"] = samples["h_coeffs"]

        return processed, np.array(losses)

    def tune(
        self,
        observations: jnp.ndarray,
        val_observations: jnp.ndarray,
        n_trials: int = 30,
        train_iterations: int = 500,
        search_space: Optional[Dict] = None,
        x0=None,
        P0=None,
        n_startup_trials: int = 5,
        direction: str = "minimize",
        **model_kwargs,
    ) -> Dict:
        """
        Optuna hyperparameter search over lasso_coeff (and optionally learning_rate,
        clip_norm). Objective: filter NLL on val_observations with median posterior params.
        """
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        _space = {
            "lasso_coeff": (1e-4, 10.0, "log"),
            "learning_rate": (1e-3, 5e-2, "log"),
            "clip_norm": (1.0, 50.0, "log"),
        }
        if search_space is not None:
            _space.update(search_space)

        def _suggest(trial, name, spec):
            low, high, scale = spec
            if scale == "log":
                return trial.suggest_float(name, low, high, log=True)
            return trial.suggest_float(name, low, high)

        def objective(trial):
            lasso = _suggest(trial, "lasso_coeff", _space["lasso_coeff"])
            lr = _suggest(trial, "learning_rate", _space["learning_rate"])
            clip = _suggest(trial, "clip_norm", _space["clip_norm"])
            independent = trial.suggest_categorical("independent", [True, False])

            # Build a trial model with the candidate hyperparams
            trial_model = dataclasses.replace(
                self, lasso_coeff=lasso, independent=independent
            )

            posterior_params, _ = trial_model.train(
                observations=observations,
                iterations=train_iterations,
                learning_rate=lr,
                clip_norm=clip,
                x0=x0,
                P0=P0,
                **model_kwargs,
            )

            # Evaluate: filter NLL on val_observations with median posterior params
            l_med = jnp.median(posterior_params["lambda_samples"], axis=0)
            s_med = jnp.median(posterior_params["sigma_samples"], axis=0)
            c_med = (
                jnp.median(posterior_params["corr_factor_samples"], axis=0)
                if "corr_factor_samples" in posterior_params
                else jnp.eye(l_med.shape[-1], dtype=jnp.float64)
            )

            h_med = (
                jnp.median(posterior_params["h_coeffs_samples"], axis=0)
                if "h_coeffs_samples" in posterior_params
                else None
            )

            H_eff_val = None
            if h_med is not None and self._H_mask is not None:
                H_eff_val = self._H_base + jnp.tensordot(h_med, self._H_mask, axes=1)

            val_obs = jnp.asarray(val_observations, dtype=jnp.float64)
            # Ensure partition dimension
            if val_obs.ndim == 2:
                val_obs = val_obs[None, ...]

            def _nll_partition(obs_p):
                out = self.decoder.forward(
                    y=obs_p,
                    lmbdas=l_med,
                    sigmas=s_med,
                    cholesky_noise_factor=c_med,
                    H_eff=H_eff_val,  # Passed through!
                    dt=self.time_step,
                    run_smoother=False,
                )
                return out["nll"]

            nlls = jax.vmap(_nll_partition)(val_obs)
            return float(jnp.mean(nlls))

        sampler = TPESampler(
            n_startup_trials=n_startup_trials,
            multivariate=True,
            warn_independent_sampling=False,
            seed=self.rng_seed,
        )
        study = optuna.create_study(direction=direction, sampler=sampler)
        study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

        best = study.best_params
        print(f"\nBest NLL: {study.best_value:.6f}")
        print(f"Best params: {best}")

        return {
            "best_params": best,
            "best_nll": study.best_value,
            "study": study,
        }

    def infer(
        self,
        observations,
        posterior_params,
        x0=None,
        P0=None,
        controls=None,
        n_samples: int = 100,
        smooth: bool = True,
        skip_first_predict: bool = False,
    ) -> PredictionResult:
        if "mapper_results" in posterior_params and not posterior_params.get(
            "_mapper_infer_bound", False
        ):
            mapper_model = posterior_params.get("mapper_model", self.mapper_model)
            phi_fn = posterior_params.get("mapper_phi_fn", self.mapper_phi_fn)
            inject_channel = posterior_params.get(
                "mapper_inject_channel", self.mapper_inject_channel
            )
            if (
                mapper_model is not None
                and phi_fn is not None
                and inject_channel is not None
            ):
                R_base = posterior_params.get("mapper_R_base", self.mapper_R_base)
                R_base = self.decoder.R if R_base is None else R_base
                mapper_results = posterior_params["mapper_results"]
                per_partition = posterior_params.get(
                    "mapper_per_partition", self.mapper_per_partition
                )
                if (
                    isinstance(mapper_results, (list, tuple))
                    and len(mapper_results) > 1
                    and per_partition
                ):
                    injection_fn = mapper_model.combine_partitioned_injection_fns(
                        mapper_results, phi_fn, inject_channel, R_base
                    )
                else:
                    representative = (
                        mapper_results[0]
                        if isinstance(mapper_results, (list, tuple))
                        else mapper_results
                    )
                    injection_fn = mapper_model.get_partitioned_injection_fn(
                        representative, phi_fn, inject_channel, R_base
                    )
                bound_model = self._with_mapper_injection(injection_fn)
                bound_params = dict(posterior_params)
                bound_params["_mapper_infer_bound"] = True
                return bound_model.infer(
                    observations,
                    bound_params,
                    x0=x0,
                    P0=P0,
                    controls=controls,
                    n_samples=n_samples,
                    smooth=smooth,
                    skip_first_predict=skip_first_predict,
                )

        l_samples, s_samples = (
            posterior_params["lambda_samples"],
            posterior_params["sigma_samples"],
        )
        h_samples = posterior_params.get("h_coeffs_samples")

        l_med = jnp.median(l_samples, axis=0, keepdims=True)
        s_med = jnp.median(s_samples, axis=0, keepdims=True)
        c_med = (
            jnp.median(posterior_params["corr_factor_samples"], axis=0, keepdims=True)
            if "corr_factor_samples" in posterior_params
            else None
        )
        h_med = (
            jnp.median(h_samples, axis=0, keepdims=True)
            if h_samples is not None
            else None
        )

        median_mean, median_cov = self._inference_engine(
            observations,
            controls,
            l_med[0],
            s_med[0],
            (
                c_med[0]
                if c_med is not None
                else jnp.eye(l_med.shape[-1], dtype=jnp.float64)
            ),
            h_med[0] if h_med is not None else None,
            x0,
            P0,
            skip_first_step=skip_first_predict,
            use_smoother=smooth,
        )

        rng = np.random.RandomState(self.rng_seed)
        idx = rng.choice(
            l_samples.shape[0], min(l_samples.shape[0], n_samples), replace=False
        )
        l_sub, s_sub = l_samples[idx], s_samples[idx]
        if "corr_factor_samples" in posterior_params:
            c_sub = posterior_params["corr_factor_samples"][idx]
        else:  # Independent case
            n_sampled = l_sub.shape[0]
            dim = l_sub.shape[-1]
            c_sub = jnp.broadcast_to(
                jnp.eye(dim, dtype=jnp.float64), (n_sampled, dim, dim)
            )

        h_sub = h_samples[idx] if h_samples is not None else None

        if l_sub.ndim == 1:
            l_sub = l_sub[:, None]
        if s_sub.ndim == 1:
            s_sub = s_sub[:, None]

        # FIX: Create a closure to bind static arguments before vmapping
        def rollout_wrapper(l, s, c, h):
            return self._inference_engine(
                observations,
                controls,
                l,
                s,
                c,
                h,
                x0,
                P0,
                skip_first_step=skip_first_predict,
                use_smoother=smooth,
            )

        c_in_axis = 0 if c_sub is not None else None
        h_in_axis = 0 if h_sub is not None else None
        vmapped_rollout = jax.vmap(
            rollout_wrapper, in_axes=(0, 0, c_in_axis, h_in_axis)
        )
        all_means, all_covs = vmapped_rollout(l_sub, s_sub, c_sub, h_sub)

        within_cov = jnp.mean(all_covs, axis=0)  # (P, T, D, D)

        S = all_means.shape[0]
        if S > 1:
            m_bar = jnp.mean(all_means, axis=0, keepdims=True)  # (1, P, T, D)
            residuals = all_means - m_bar  # (S, P, T, D)
            between_cov = jnp.einsum("sptd,spte->ptde", residuals, residuals) / (
                S - 1
            )  # (P, T, D, D)
        else:
            between_cov = jnp.zeros_like(within_cov)

        total_cov = within_cov + between_cov

        return PredictionResult(
            mean=np.array(median_mean),
            samples=np.array(all_means),
            cov=np.array(total_cov),
        )

    def _rollout_logic(
        self,
        observations,
        controls,
        lmbdas,
        sigmas,
        corr,
        h_coeffs,
        x0,
        P0,
        skip_first_step=False,
        use_smoother=False,
    ):
        H_eff = None
        if h_coeffs is not None and self._H_mask is not None:
            H_eff = self._H_base + jnp.tensordot(h_coeffs, self._H_mask, axes=1)

        if self.spatial:
            out = self.decoder.spatial_forward(
                y_all=observations,
                lmbdas=lmbdas,
                sigmas=sigmas,
                cholesky_noise_factor=corr,
                H_eff=H_eff,  # Passed through!
                x0_all=x0,
                P0_all=P0,
                dt=self.time_step,
                run_smoother=use_smoother,
            )
            if use_smoother:
                return out["x_smooth"], out["P_smooth"]
            return out["x_hist"], out["P_hist"]

        def single_partition_forward(obs, x0_p, P0_p, u_p):
            return self.decoder.forward(
                y=obs,
                lmbdas=lmbdas,
                sigmas=sigmas,
                cholesky_noise_factor=corr,
                H_eff=H_eff,  # Passed through!
                x0=x0_p,
                P0=P0_p,
                dt=self.time_step,
                return_prior=True,
                return_covs=True,
                u=u_p,
                skip_first_predict=skip_first_step,
                run_smoother=use_smoother,
            )

        vmap_axes = (
            0,
            0 if x0 is not None else None,
            0 if P0 is not None else None,
            0 if controls is not None else None,
        )

        out = jax.vmap(single_partition_forward, in_axes=vmap_axes)(
            observations, x0, P0, controls
        )
        if use_smoother:
            return out["x_smooth"], out["P_smooth"]
        return out["x_hist"], out["P_hist"]


def make_lrd_noise(
    x_vec,
    q_d,
    rank=8,
    sigma_macro=None,
    method="fourier",
    rbf_lengthscale=None,
):
    """
    Build Low-Rank + Diagonal (LR+D) process noise for spatial PDEs.

        Q_d = L L^T + q_d * I

    where L (N_x x rank) captures spatially correlated macro-uncertainty and
    q_d * I captures independent per-grid-point micro-jitter. Pass the result
    directly as Q_d_override in malliavin_uq.

    Why LR+D instead of q_d * I alone:
        q_d * I assumes every grid point is perturbed independently — fine for
        numerical truncation error but misses correlated physics (e.g. a smooth
        wave-like perturbation affects many neighbouring points together).
        L L^T injects that smooth spatial correlation without the O(N_x^3) cost
        of a full dense matrix: the Lyapunov update Phi P Phi^T + Q_d only needs
        to handle L L^T via rank-r outer products, costing O(N_x * rank).

    Parameters
    ----------
    x_vec : ndarray (N_x,)
        Spatial grid coordinates.
    q_d : float
        Diagonal micro-jitter — independent noise at each grid point.
        Rule of thumb for FD solvers: q_d = c * dx^2 * dt, c ~ 1e-4.
    rank : int
        Number of columns in L (number of correlated modes). r=5-20 for 1D PDEs.
        More rank = smoother, more correlated uncertainty; diminishing returns
        past ~15 since physical energy decays spectrally.
    sigma_macro : float, optional
        Amplitude of the low-rank modes. Scales the correlated part.
        Default: sqrt(q_d) (same order as the diagonal part).
    method : str
        'fourier' — columns of L are low-frequency sine/cosine modes.
                    Natural for periodic domains (Burgers, Allen-Cahn).
                    Modes: sin(k*x), cos(k*x) for k=1..rank//2.
        'rbf'    — columns of L are RBF bumps at r evenly-spaced inducing points.
                    Natural for non-periodic or localised uncertainty.
                    L[i,j] = sigma_macro * exp(-(x_i - z_j)^2 / (2*l^2))
    rbf_lengthscale : float, optional
        Lengthscale l for method='rbf'. Default: domain_length / rank.

    Returns
    -------
    Q_d : ndarray (N_x, N_x)
        LR+D noise matrix, ready to pass as Q_d_override.
    L   : ndarray (N_x, rank)
        Low-rank factor (returned for inspection / tuning).
    """
    import numpy as _np

    x_vec = _np.asarray(x_vec, dtype=_np.float64)
    N_x   = len(x_vec)
    q_d   = float(q_d)
    if x_vec.ndim != 1 or N_x < 2 or not _np.all(_np.isfinite(x_vec)):
        raise ValueError("x_vec must contain at least two finite grid coordinates")
    if not _np.isfinite(q_d) or q_d < 0.0:
        raise FloatingPointError(f"q_d must be finite and nonnegative, got {q_d}")
    if sigma_macro is None:
        sigma_macro = float(_np.sqrt(q_d))
    sigma_macro = float(sigma_macro)
    if not _np.isfinite(sigma_macro) or sigma_macro < 0.0:
        raise FloatingPointError(
            f"sigma_macro must be finite and nonnegative, got {sigma_macro}"
        )

    if method == "fourier":
        cols = []
        n_pairs = rank // 2
        domain  = float(x_vec[-1] - x_vec[0] + (x_vec[1] - x_vec[0]))  # period
        for k in range(1, n_pairs + 1):
            cols.append(_np.sin(2.0 * _np.pi * k * x_vec / domain))
            cols.append(_np.cos(2.0 * _np.pi * k * x_vec / domain))
        if rank % 2 == 1:  # odd rank: add one more sine at next freq
            k = n_pairs + 1
            cols.append(_np.sin(2.0 * _np.pi * k * x_vec / domain))
        L = sigma_macro * _np.column_stack(cols[:rank]) / _np.sqrt(N_x)

    elif method == "rbf":
        domain = float(x_vec[-1] - x_vec[0])
        l      = rbf_lengthscale if rbf_lengthscale is not None else domain / rank
        z      = _np.linspace(x_vec[0], x_vec[-1], rank)
        L      = sigma_macro * _np.exp(
            -0.5 * ((x_vec[:, None] - z[None, :]) / l) ** 2
        )

    else:
        raise ValueError(f"method must be 'fourier' or 'rbf', got '{method}'")

    Q_d = _np.einsum("ir,jr->ij", L, L, optimize=True) + q_d * _np.eye(
        N_x, dtype=_np.float64
    )
    return Q_d, L


def _sym_psd(P, jitter=1e-12, min_eig_tol=-1e-10):
    P = np.asarray(P, dtype=np.float64)
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if not np.all(np.isfinite(P)):
        bad = int(P.size - np.count_nonzero(np.isfinite(P)))
        raise FloatingPointError(f"covariance contains {bad} non-finite entries")
    P = 0.5 * (P + P.T)
    if P.shape[0] > 64:
        idx = np.diag_indices_from(P)
        P[idx] = np.clip(P[idx], 0.0, None)
        return P
    eigvals = np.linalg.eigvalsh(P)
    if eigvals.size and np.min(eigvals) < min_eig_tol:
        P = P + (-float(np.min(eigvals)) + jitter) * np.eye(P.shape[0])
    return 0.5 * (P + P.T)


def _dense_to_dplr(P, rank=None, jitter=1e-12):
    P = _sym_psd(P, jitter=jitter)
    n = P.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float64), np.zeros((0, 0), dtype=np.float64)

    eigvals, eigvecs = np.linalg.eigh(P)
    eigvals = np.clip(eigvals, 0.0, None)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    if rank is None:
        keep = int(np.sum(eigvals > jitter))
    else:
        keep = min(max(int(rank), 0), n)
        keep = min(keep, int(np.sum(eigvals > jitter)))

    if keep == 0:
        diag = np.clip(np.diag(P), 0.0, None)
        factor = np.zeros((n, 0), dtype=np.float64)
        return diag, factor

    vals = eigvals[:keep]
    vecs = eigvecs[:, :keep]
    factor = vecs * np.sqrt(vals)[None, :]
    factor_covariance = np.einsum("ir,jr->ij", factor, factor, optimize=True)
    residual = _sym_psd(P - factor_covariance, jitter=jitter)
    diag = np.clip(np.diag(residual), 0.0, None)
    return diag, factor


def _dplr_to_dense(diag, factor):
    diag = np.asarray(diag, dtype=np.float64).reshape(-1)
    factor = np.asarray(factor, dtype=np.float64)
    if not np.all(np.isfinite(diag)) or not np.all(np.isfinite(factor)):
        raise FloatingPointError("DPLR diagonal/factor contains non-finite values")
    P = np.diag(diag)
    if factor.size:
        P = P + np.einsum("ir,jr->ij", factor, factor, optimize=True)
    return 0.5 * (P + P.T)


def _dplr_sigma_root_lowrank(factor):
    factor = np.asarray(factor, dtype=np.float64)
    if factor.size == 0:
        return np.zeros((factor.shape[0], 0), dtype=np.float64)
    return factor


def _extract_dplr(P, rank_eff, jitter=1e-12):
    P = np.asarray(P, dtype=np.float64)
    if not np.all(np.isfinite(P)):
        bad = int(P.size - np.count_nonzero(np.isfinite(P)))
        raise FloatingPointError(
            f"cannot compress DPLR covariance: {bad} non-finite entries; "
            "the propagated model or its uncertainty dynamics became unstable"
        )
    P = 0.5 * (P + P.T)
    rank_eff = min(max(int(rank_eff), 0), P.shape[0])
    if rank_eff == 0:
        return np.clip(np.diag(P), 0.0, None), np.zeros((P.shape[0], 0), dtype=np.float64)
    if P.shape[0] <= 64:
        return _dense_to_dplr(P, rank=rank_eff, jitter=jitter)

    # P is symmetric PSD, so use a symmetric randomized eigendecomposition.
    # Generic randomized SVD performs power-iteration normalization on zero or
    # near-zero directions for these DPLR covariances, producing thousands of
    # divide/overflow warnings despite a finite result.  Projecting onto a
    # small orthonormal subspace and solving its symmetric eigenproblem is both
    # cheaper and numerically appropriate for a covariance matrix.
    oversample = min(8, max(P.shape[0] - rank_eff, 0))
    sample_rank = min(P.shape[0], rank_eff + oversample)
    rng = np.random.default_rng(0)
    omega = rng.standard_normal((P.shape[0], sample_rank))
    matrix_scale = max(float(np.max(np.abs(P))), jitter)
    P_scaled = P / matrix_scale
    sample = np.einsum("ij,jk->ik", P_scaled, omega, optimize=True)
    Q, _ = np.linalg.qr(sample, mode="reduced")
    covariance_times_basis = np.einsum(
        "ij,jk->ik", P_scaled, Q, optimize=True
    )
    projected = np.einsum(
        "ji,jk->ik", Q, covariance_times_basis, optimize=True
    )
    projected = 0.5 * (projected + projected.T)
    eigvals, eigvecs = np.linalg.eigh(projected)
    order = np.argsort(eigvals)[::-1][:rank_eff]
    S = np.clip(eigvals[order] * matrix_scale, 0.0, None)
    U = np.einsum("ij,jk->ik", Q, eigvecs[:, order], optimize=True)
    factor = U * np.sqrt(S)[None, :]
    residual = np.diag(P) - np.sum(factor * factor, axis=1)
    diag = np.clip(residual, 0.0, None)
    return diag, factor


def _sample_mvn(mean, cov, n_samples, rng, jitter=1e-12):
    mean = np.asarray(mean, dtype=np.float64).reshape(-1)
    cov = np.asarray(cov, dtype=np.float64)
    if cov.shape != (mean.size, mean.size):
        raise ValueError("cov must have shape (len(mean), len(mean))")
    cov = _sym_psd(cov, jitter=jitter)
    if mean.size == 0:
        return np.zeros((int(n_samples), 0), dtype=np.float64)
    # NumPy's SVD sampler emits divide/overflow warnings for an exactly zero
    # covariance. Deterministic initial conditions are common in prognosis, so
    # handle zero and diagonal beliefs directly and avoid unnecessary SVDs.
    if not np.any(cov):
        return np.broadcast_to(mean, (int(n_samples), mean.size)).copy()
    diagonal = np.diag(cov)
    off_diagonal = cov - np.diag(diagonal)
    if not np.any(off_diagonal):
        return mean + rng.standard_normal((int(n_samples), mean.size)) * np.sqrt(
            np.maximum(diagonal, 0.0)
        )
    # NumPy's multivariate_normal SVD path can emit internal matmul overflow
    # warnings for large, strongly correlated spatial covariances even when
    # the covariance and resulting samples are finite.  We have already
    # projected to a symmetric PSD matrix, so an explicit eigensystem gives
    # the same Gaussian draw without that unstable code path.
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    factor = eigvecs * np.sqrt(eigvals)[None, :]
    noise = rng.standard_normal((int(n_samples), mean.size))
    samples = mean + noise @ factor.T
    if not np.all(np.isfinite(samples)):
        raise FloatingPointError("non-finite multivariate-normal samples")
    return samples


def particle_rollout_prognosis(
    z0_mean,
    P0_z,
    c_mean,
    Sigma_c,
    step_fn,
    n_steps,
    Q_z=None,
    derived_fns=None,
    n_particles=500,
    seed=0,
    jitter=1e-12,
    show_progress=False,
    progress_desc=None,
):
    """
    Monte Carlo prognosis rollout through the same solver used by DPLR-UT.

    Coefficients are sampled once per particle and kept fixed through time.
    State process noise Q_z, when provided, is sampled independently per
    particle and time step after applying step_fn.
    """
    z0_mean = np.asarray(z0_mean, dtype=np.float64).reshape(-1)
    c_mean = np.asarray(c_mean, dtype=np.float64).reshape(-1)
    n_steps = int(n_steps)
    n_particles = int(n_particles)
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if n_particles <= 0:
        raise ValueError("n_particles must be positive")

    rng = np.random.default_rng(seed)
    z_particles = _sample_mvn(z0_mean, P0_z, n_particles, rng, jitter=jitter)
    c_particles = _sample_mvn(c_mean, Sigma_c, n_particles, rng, jitter=jitter)
    n_z = z0_mean.size

    if Q_z is None:
        Q_z = np.zeros((n_z, n_z), dtype=np.float64)
    else:
        Q_z = np.asarray(Q_z, dtype=np.float64)
    if Q_z.shape != (n_z, n_z):
        raise ValueError("Q_z must have shape (len(z0_mean), len(z0_mean))")
    Q_z = _sym_psd(Q_z, jitter=jitter)
    has_process_noise = bool(np.any(np.abs(Q_z) > 0.0))

    trajectories = np.zeros((n_particles, n_steps, n_z), dtype=np.float64)
    trajectories[:, 0, :] = z_particles
    nominal_trajectory = np.zeros((n_steps, n_z), dtype=np.float64)
    nominal_trajectory[0] = z0_mean
    derived_samples = {}
    nominal_derived = {}

    if derived_fns:
        for name, fn in derived_fns.items():
            value0 = np.asarray(
                fn(
                    0,
                    jnp.asarray(z_particles[0], dtype=jnp.float64),
                    jnp.asarray(c_particles[0], dtype=jnp.float64),
                ),
                dtype=np.float64,
            )
            derived_samples[name] = np.zeros(
                (n_particles, n_steps) + value0.shape, dtype=np.float64
            )
            nominal_derived[name] = np.zeros((n_steps,) + value0.shape, dtype=np.float64)

    step_iter = range(n_steps)
    if show_progress:
        step_iter = tqdm(
            step_iter,
            total=n_steps,
            desc=progress_desc or "particle rollout",
            leave=False,
            dynamic_ncols=True,
        )

    for k in step_iter:
        if derived_fns:
            for name, fn in derived_fns.items():
                nominal_derived[name][k] = np.asarray(
                    fn(
                        k,
                        jnp.asarray(nominal_trajectory[k], dtype=jnp.float64),
                        jnp.asarray(c_mean, dtype=jnp.float64),
                    ),
                    dtype=np.float64,
                )
                for i in range(n_particles):
                    derived_samples[name][i, k] = np.asarray(
                        fn(
                            k,
                            jnp.asarray(z_particles[i], dtype=jnp.float64),
                            jnp.asarray(c_particles[i], dtype=jnp.float64),
                        ),
                        dtype=np.float64,
                    )
        if k >= n_steps - 1:
            continue

        z_nominal_next = np.asarray(
            step_fn(
                k,
                jnp.asarray(nominal_trajectory[k], dtype=jnp.float64),
                jnp.asarray(c_mean, dtype=jnp.float64),
            ),
            dtype=np.float64,
        ).reshape(-1)
        if z_nominal_next.shape != (n_z,):
            raise ValueError("step_fn must return shape (len(z0_mean),)")
        nominal_trajectory[k + 1] = z_nominal_next

        next_particles = np.zeros_like(z_particles)
        for i in range(n_particles):
            z_next = np.asarray(
                step_fn(
                    k,
                    jnp.asarray(z_particles[i], dtype=jnp.float64),
                    jnp.asarray(c_particles[i], dtype=jnp.float64),
                ),
                dtype=np.float64,
            ).reshape(-1)
            if z_next.shape != (n_z,):
                raise ValueError("step_fn must return shape (len(z0_mean),)")
            next_particles[i] = z_next

        if has_process_noise:
            next_particles = next_particles + _sample_mvn(
                np.zeros(n_z, dtype=np.float64),
                Q_z,
                n_particles,
                rng,
                jitter=jitter,
            )
        z_particles = next_particles
        trajectories[:, k + 1, :] = z_particles

    return {
        "samples_state": trajectories,
        "mean_state": nominal_trajectory,
        "ensemble_mean_state": np.mean(trajectories, axis=0),
        "std_state": np.std(trajectories, axis=0, ddof=1)
        if n_particles > 1
        else np.zeros_like(trajectories[0]),
        "samples_coeff": c_particles,
        "samples_derived": derived_samples,
        "mean_derived": nominal_derived,
        "ensemble_mean_derived": {
            name: np.mean(samples, axis=0) for name, samples in derived_samples.items()
        },
        "std_derived": {
            name: np.std(samples, axis=0, ddof=1)
            if n_particles > 1
            else np.zeros_like(samples[0])
            for name, samples in derived_samples.items()
        },
    }


def crps_ensemble(samples, truth):
    """Closed-form CRPS for equally weighted ensemble samples."""
    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if samples.ndim < 2:
        raise ValueError("samples must have shape (n_particles, ...)")
    if samples.shape[1:] != truth.shape:
        raise ValueError("truth must have shape samples.shape[1:]")
    term1 = np.mean(np.abs(samples - truth[None, ...]), axis=0)
    sorted_samples = np.sort(samples, axis=0)
    n = sorted_samples.shape[0]
    if n <= 1:
        term2 = np.zeros_like(term1)
    else:
        weights = np.arange(1, n + 1, dtype=np.float64).reshape(
            (n,) + (1,) * (sorted_samples.ndim - 1)
        )
        pairwise_mean_abs = (
            2.0
            * np.sum((2.0 * weights - n - 1.0) * sorted_samples, axis=0)
            / (n * n)
        )
        term2 = 0.5 * pairwise_mean_abs
    return float(np.mean(term1 - term2))


def crps_gaussian(mu, std, truth):
    """Mean Gaussian CRPS for scalar marginals."""
    mu = np.asarray(mu, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if mu.shape != truth.shape:
        raise ValueError("mu and truth must have the same shape")
    if std.shape != truth.shape:
        std = np.broadcast_to(std, truth.shape)
    std = np.maximum(std, 1e-12)
    z = (truth - mu) / std
    cdf = 0.5 * (1.0 + sps.erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)
    crps = std * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def dplr_ut_uq(
    trajectory,
    step_fn,
    c_mean,
    Sigma_c,
    P0_z=None,
    Q_z=None,
    rank=None,
    alpha=1.0,
    beta=2.0,
    kappa=0.0,
    jitter=1e-12,
    psd_check_interval=100,
    max_var=None,
    derived_fns=None,
    return_cov_state=False,
):
    """
    Joint augmented DPLR unscented-transform covariance propagation.

    The augmented covariance is initialized as block_diag(P0_z, Sigma_c), and
    sigma points are generated on the full augmented vector [z, c]. Each sigma
    point is propagated through step_fn with its own state and coefficient
    perturbation, so state/coefficient cross-covariance is reconstructed
    directly instead of through Jacobians or a separate coefficient pass.

    Parameters
    ----------
    trajectory : ndarray (N, n_z)
        Initial/reference trajectory used for shape, horizon, and the initial
        state. The propagated UT mean is stored in ``ut_mean_state`` and sigma
        points are centered on this running mean after the initial step, not
        re-centered on the supplied reference trajectory at every time.
    step_fn : callable
        Signature ``step_fn(k, z, c) -> z_next`` for one time step.
    c_mean : ndarray (n_c,)
        Coefficient mean.
    Sigma_c : ndarray (n_c, n_c)
        Coefficient covariance.
    P0_z : ndarray (n_z, n_z), optional
        Initial state covariance. Defaults to zero.
    Q_z : ndarray (n_z, n_z), optional
        Additive state process covariance per step. Defaults to zero.
    rank : int, optional
        Maximum low-rank factor width retained after each covariance update.
        Defaults to min(n_z + n_c, 16). For small ODEs this is full-rank
        ordinary augmented UT; pass rank >= n_z + n_c to force full-rank
        covariance propagation for larger systems.
    alpha, beta, kappa : float
        Unscented-transform scaling parameters.
    jitter : float
        Numerical PSD repair jitter.
    psd_check_interval : int
        Clip the retained DPLR diagonal to non-negative values every this many
        steps; 0 disables checks. The low-rank factor is PSD by construction.
    max_var : float, optional
        Cap augmented marginal variances after each update.
    derived_fns : dict[str, callable], optional
        Derived quantities with signature ``fn(k, z, c) -> scalar or array``.
        Variances are reconstructed with the same augmented sigma points.
    return_cov_state : bool
        Include dense state covariance history in the return dict.

    Returns
    -------
    dict
        Includes var_state, std_state, cov_cross, cov_coeff, dplr_diag,
        dplr_factor, ut_mean_state, var_derived, std_derived, and optionally
        cov_state.
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    if trajectory.ndim != 2:
        raise ValueError("trajectory must have shape (N, n_z)")

    N, n_z = trajectory.shape
    c_mean = np.asarray(c_mean, dtype=np.float64).reshape(-1)
    n_c = c_mean.shape[0]
    aug_dim = n_z + n_c
    if N == 0:
        raise ValueError("trajectory must contain at least one time step")
    rank_eff = min(aug_dim, 16) if rank is None else min(max(int(rank), 0), aug_dim)

    Sigma_c = np.asarray(Sigma_c, dtype=np.float64)
    if Sigma_c.shape != (n_c, n_c):
        raise ValueError("Sigma_c must have shape (len(c_mean), len(c_mean))")
    Sigma_c = _sym_psd(Sigma_c, jitter=jitter)

    if P0_z is None:
        P0_z = np.zeros((n_z, n_z), dtype=np.float64)
    else:
        P0_z = np.asarray(P0_z, dtype=np.float64)
    if P0_z.shape != (n_z, n_z):
        raise ValueError("P0_z must have shape (n_z, n_z)")
    P0_z = _sym_psd(P0_z, jitter=jitter)

    if Q_z is None:
        Q_z = np.zeros((n_z, n_z), dtype=np.float64)
    else:
        Q_z = np.asarray(Q_z, dtype=np.float64)
    if Q_z.shape != (n_z, n_z):
        raise ValueError("Q_z must have shape (n_z, n_z)")
    Q_z = _sym_psd(Q_z, jitter=jitter)

    Q_aug = np.zeros((aug_dim, aug_dim), dtype=np.float64)
    Q_aug[:n_z, :n_z] = Q_z

    P_aug = np.zeros((aug_dim, aug_dim), dtype=np.float64)
    P_aug[:n_z, :n_z] = P0_z
    P_aug[n_z:, n_z:] = Sigma_c
    dplr_diag, dplr_factor = _extract_dplr(P_aug, rank_eff=rank_eff, jitter=jitter)

    var_state = np.zeros((N, n_z), dtype=np.float64)
    cov_cross = np.zeros((N, n_z, n_c), dtype=np.float64)
    cov_coeff = np.zeros((N, n_c, n_c), dtype=np.float64)
    ut_mean_state = np.array(trajectory, copy=True)
    dplr_diag_hist = np.zeros((N, aug_dim), dtype=np.float64)
    max_rank = rank_eff
    dplr_factor_hist = np.zeros((N, aug_dim, max_rank), dtype=np.float64)
    cov_state = (
        np.zeros((N, n_z, n_z), dtype=np.float64) if return_cov_state else None
    )
    mean_derived = {}
    var_derived = {}

    for k in range(N):
        P_aug = _dplr_to_dense(dplr_diag, dplr_factor)
        var_state[k] = np.diag(P_aug)[:n_z]
        cov_cross[k] = P_aug[:n_z, n_z:]
        cov_coeff[k] = P_aug[n_z:, n_z:]
        dplr_diag_hist[k] = dplr_diag
        if dplr_factor.shape[1] > 0:
            cols = min(dplr_factor.shape[1], max_rank)
            dplr_factor_hist[k, :, :cols] = dplr_factor[:, :cols]
        if cov_state is not None:
            cov_state[k] = P_aug[:n_z, :n_z]
        if derived_fns:
            root_k = _dplr_sigma_root_lowrank(dplr_factor)
            q_k = root_k.shape[1]
            center_k = np.concatenate([ut_mean_state[k], c_mean])
            if q_k == 0:
                sigma_k = center_k[None, :]
                Wc_k = np.ones(1, dtype=np.float64)
            else:
                lam_k = alpha ** 2 * (q_k + kappa) - q_k
                denom_k = q_k + lam_k
                if denom_k <= 0.0:
                    raise ValueError(
                        "UT scaling requires alpha**2 * (q + kappa) > 0"
                    )
                scale_k = np.sqrt(denom_k)
                sigma_k = np.concatenate(
                    [
                        center_k[None, :],
                        center_k[None, :] + scale_k * root_k.T,
                        center_k[None, :] - scale_k * root_k.T,
                    ],
                    axis=0,
                )
                W0m_k = lam_k / denom_k
                W0c_k = W0m_k + (1.0 - alpha ** 2 + beta)
                Wi_k = 0.5 / denom_k
                Wm_k = np.concatenate(
                    [np.array([W0m_k], dtype=np.float64), np.full(2 * q_k, Wi_k)]
                )
                Wc_k = np.concatenate(
                    [np.array([W0c_k], dtype=np.float64), np.full(2 * q_k, Wi_k)]
                )
            for name, fn in derived_fns.items():
                values = np.asarray(
                    [
                        fn(
                            k,
                            jnp.asarray(point[:n_z], dtype=jnp.float64),
                            jnp.asarray(point[n_z:], dtype=jnp.float64),
                        )
                        for point in sigma_k
                    ],
                    dtype=np.float64,
                )
                if q_k == 0:
                    mean_value = values[0]
                    var_value = np.zeros(values.shape[1:], dtype=np.float64)
                else:
                    mean_value = np.tensordot(Wm_k, values, axes=(0, 0))
                    residual_values = values - mean_value
                    var_value = np.tensordot(
                        Wc_k, residual_values * residual_values, axes=(0, 0)
                    )
                if name not in mean_derived:
                    mean_derived[name] = np.zeros(
                        (N,) + np.shape(mean_value), dtype=np.float64
                    )
                if name not in var_derived:
                    var_derived[name] = np.zeros(
                        (N,) + np.shape(var_value), dtype=np.float64
                    )
                mean_derived[name][k] = mean_value
                var_derived[name][k] = var_value

        if k >= N - 1:
            continue

        if psd_check_interval > 0 and k % psd_check_interval == 0:
            dplr_diag = np.clip(dplr_diag, 0.0, None)

        root = _dplr_sigma_root_lowrank(dplr_factor)
        q = root.shape[1]
        center = np.concatenate([ut_mean_state[k], c_mean])
        Q_aug_step = Q_aug + np.diag(dplr_diag)

        if q == 0:
            z_next = np.asarray(
                step_fn(k, jnp.asarray(ut_mean_state[k]), jnp.asarray(c_mean)),
                dtype=np.float64,
            ).reshape(-1)
            if z_next.shape != (n_z,):
                raise ValueError("step_fn must return shape (n_z,)")
            ut_mean_state[k + 1] = z_next
            P_aug = Q_aug_step.copy()
        else:
            lam = alpha ** 2 * (q + kappa) - q
            denom = q + lam
            if denom <= 0.0:
                raise ValueError("UT scaling requires alpha**2 * (q + kappa) > 0")
            scale = np.sqrt(denom)
            sigma = np.concatenate(
                [
                    center[None, :],
                    center[None, :] + scale * root.T,
                    center[None, :] - scale * root.T,
                ],
                axis=0,
            )
            W0m = lam / denom
            W0c = W0m + (1.0 - alpha ** 2 + beta)
            Wi = 0.5 / denom
            Wm = np.concatenate(
                [np.array([W0m], dtype=np.float64), np.full(2 * q, Wi)]
            )
            Wc = np.concatenate(
                [np.array([W0c], dtype=np.float64), np.full(2 * q, Wi)]
            )

            propagated = np.zeros((2 * q + 1, aug_dim), dtype=np.float64)
            for i, point in enumerate(sigma):
                z_i = jnp.asarray(point[:n_z], dtype=jnp.float64)
                c_i = jnp.asarray(point[n_z:], dtype=jnp.float64)
                z_next = np.asarray(step_fn(k, z_i, c_i), dtype=np.float64).reshape(-1)
                if z_next.shape != (n_z,):
                    raise ValueError("step_fn must return shape (n_z,)")
                propagated[i, :n_z] = z_next
                propagated[i, n_z:] = point[n_z:]

            mean_aug = np.einsum("i,ij->j", Wm, propagated)
            ut_mean_state[k + 1] = mean_aug[:n_z]
            residuals = propagated - mean_aug[None, :]
            P_aug = np.einsum("i,ij,ik->jk", Wc, residuals, residuals) + Q_aug_step

        P_aug = 0.5 * (P_aug + P_aug.T)
        if max_var is not None:
            diag = np.diag(P_aug)
            over = diag > max_var
            if np.any(over):
                scale = np.where(
                    over,
                    np.sqrt(float(max_var) / np.maximum(diag, 1e-30)),
                    1.0,
                )
                P_aug = scale[:, None] * P_aug * scale[None, :]
                P_aug = 0.5 * (P_aug + P_aug.T)
        dplr_diag, dplr_factor = _extract_dplr(P_aug, rank_eff=rank_eff, jitter=jitter)

    out = {
        "var_state": var_state,
        "std_state": np.sqrt(np.clip(var_state, 0.0, None)),
        "cov_cross": cov_cross,
        "cov_coeff": cov_coeff,
        "dplr_diag": dplr_diag_hist,
        "dplr_factor": dplr_factor_hist,
        "ut_mean_state": ut_mean_state,
        "mean_derived": mean_derived,
        "var_derived": var_derived,
        "std_derived": {
            name: np.sqrt(np.clip(var, 0.0, None))
            for name, var in var_derived.items()
        },
        "Q_aug": Q_aug,
    }
    if cov_state is not None:
        out["cov_state"] = cov_state
    return out


def malliavin_uq(
    trajectory,
    drift_fn,
    theta_mean,
    Sigma_theta,
    lib,
    param_samples,
    dt,
    gp_component_idx=0,
    P0_phys=None,
    derived_fns=None,
    psd_check_interval=100,
    max_var=None,
    Q_d_override=None,
):
    """
    Malliavin/First Variation covariance propagation for prognosis UQ.

    Works for ODEs (n_x small, e.g. Duffing/FHN) and spatial PDEs (n_x large,
    e.g. Allen-Cahn with n_x=512 or Burgers with n_x=256). The only difference
    is how drift_fn and Q_d_override are set up — the algorithm is identical.

    Algorithm (O(N) in trajectory length, no Monte Carlo):
        Augmented state X_aug = [x (n_x); Z (p)]
        theta = m_theta + sigma_theta Z,  Z ~ N(0, I_p)
        Augmented Jacobian A_k = [[g_X,  g_theta @ sigma_theta],
                                  [0,    0                    ]]
        Discrete Lyapunov (exact zero-order-hold via matrix exponential):
            Phi_k   = expm(A_k * dt)
            P_aug_{k+1} = Phi_k P_aug_k Phi_k^T + Q_aug
        Marginal state variance: diag(P_aug)[:n_x] at each step.
        Jacobians g_X = d(drift)/dx and g_theta = d(drift)/dtheta are
        computed automatically via jax.jacobian — drift_fn must be JAX-traced
        through all operations (FFT, Rusanov flux, polynomials, etc.).

    Using with MappingModel output:
        After fitting a mapper, extract theta as:
            theta_mean  = np.concatenate([known_mu.ravel(),
                                          active_weights])   # known + active
            Sigma_theta = scipy.linalg.block_diag(
                              known_Sigma,
                              np.diag(active_variances))
        Then write drift_fn to call the same polynomial basis as the mapper:

            # Parse exponents from active_names (works for any degree/dim)
            def _exp(name): return int(name.split("^")[1]) if "^" in name else 1
            exps = jnp.array([_exp(n) for n in mapper_result.active_names])

            def drift_fn(k, x, theta):
                # For ODEs: x = [q, qdot, ...], scalar output per state
                # For PDEs: x = full spatial field (N_x,), vector output
                beta = theta[n_known:]          # active mapper weights
                phi  = x ** exps               # polynomial basis (broadcast)
                eta  = phi @ beta              # mapper prediction
                return physics_drift(x) - eta  # e.g. -eta for Burgers

        For spatial PDEs use Q_d_override. Two options, both avoid N_x x N_x Van Loan:

        Option 1 — scalar noise (independent at every grid point):
            _, Qd = discretize_lti_van_loan(dt, F, L, Q)
            Q_d_override = float(Qd[0, 0]) * np.eye(N_x)

        Option 2 — LR+D (recommended): captures spatially correlated noise
        via low-frequency modes L plus independent jitter q_d * I:
            Q_d_override, _ = make_lrd_noise(
                x_vec, q_d=c * dx**2 * dt, rank=8, method='fourier'
            )
        This adds smooth spatial correlation (nearby grid points perturbed
        together) without the O(N_x^3) cost of a dense matrix.

    Parameters
    ----------
    trajectory : ndarray (N, n_x)
        Mean prognosis trajectory. For PDEs: (N_t, N_x) — time-first.
    drift_fn : callable
        Signature: ``(k: int, x: jnp.ndarray (n_x,), theta: jnp.ndarray (p,))
                     -> jnp.ndarray (n_x,)``
        k is a plain Python int (not JAX-traced); use it to index per-step
        arrays (forcing, branch indicators) captured via closure.
        Must be JAX-differentiable w.r.t. x and theta (argnums 1 and 2).
    theta_mean : ndarray (p,)
        Posterior mean of parameters (mapper weights, PDE coefficients, etc.).
    Sigma_theta : ndarray (p, p)
        Posterior covariance of parameters.
    lib : ComponentLibrary
        Used for Van Loan GP process noise when Q_d_override is None.
    param_samples : dict
        Must contain "lambda_samples" (S, n_comp) and "sigma_samples" (S, n_comp).
        Used to compute posterior-mean GP hyperparameters for Q_d.
    dt : float
        Uniform time step.
    gp_component_idx : int
        Which lib component to use for Q_d. Default 0.
    P0_phys : ndarray (n_x, n_x), optional
        Initial physical covariance. Default: zeros (deterministic IC).
    derived_fns : dict[str, callable], optional
        Scalar derived quantities: ``(k, x, theta) -> scalar``.
        Variance propagated via J_aug @ P_aug @ J_aug where J_aug = [df/dx, df/dtheta @ sigma_theta].
        Useful for ODE outputs (force, energy). For PDE fields, derive variances
        post-hoc via first-order linearization using var_state output.
    psd_check_interval : int
        Repair negative eigenvalues every this many steps. 0 = disabled. Default 100.
    max_var : float, optional
        Cap any diagonal of P_aug at this value to prevent runaway growth in
        locally-unstable systems (limit cycles, shock regions). Recommended:
        set to 4 * signal_variance (4-sigma^2 of the trajectory).
    Q_d_override : ndarray (n_x, n_x), optional
        Directly supply Q_d for the physical block. Recommended for spatial PDEs
        where n_x is large. Two choices (see make_lrd_noise):
          - q_d * I_nx: same scalar noise at every grid point, no spatial correlation.
          - L @ L.T + q_d * I: LR+D; adds correlated macro-uncertainty via r Fourier
            or RBF modes while keeping cost O(N_x * r). Physically meaningful for
            continuous media where unmodeled physics perturbs neighbouring points together.
        When provided, lib/param_samples/gp_component_idx are ignored for Q_d.

    Returns
    -------
    dict with keys:
        "var_state"  : ndarray (N, n_x)    diagonal of P_aug physical block
        "std_state"  : ndarray (N, n_x)    sqrt of var_state
        "var_derived": dict[str, ndarray (N,)]
        "std_derived": dict[str, ndarray (N,)]
        "sigma_theta": ndarray (p, p)      lower Cholesky of Sigma_theta
        "Q_aug"      : ndarray (n_x+p, n_x+p)
    """
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.ndim == 1:
        trajectory = trajectory[:, None]
    N, n_x = trajectory.shape
    theta_mean = np.asarray(theta_mean, dtype=np.float64).reshape(-1)
    p = theta_mean.shape[0]
    aug_dim = n_x + p

    # Cholesky of Sigma_theta (adaptive jitter for near-singular inputs)
    Sigma_theta = np.asarray(Sigma_theta, dtype=np.float64)
    Sigma_theta = 0.5 * (Sigma_theta + Sigma_theta.T)
    _jitter = 1e-15
    while True:
        try:
            sigma_theta = sla.cholesky(Sigma_theta + _jitter * np.eye(p), lower=True)
            break
        except sla.LinAlgError:
            _jitter *= 10.0

    # JAX Jacobians w.r.t. x (argnums=1) and theta (argnums=2); k is Python int, not traced
    _jac_x = jax.jacobian(drift_fn, argnums=1)
    _jac_theta = jax.jacobian(drift_fn, argnums=2)

    # JAX grads for derived quantities — same (k, x, theta) convention
    _grad_derived: Dict[str, tuple] = {}
    if derived_fns:
        for name, fn in derived_fns.items():
            _grad_derived[name] = (
                jax.grad(fn, argnums=1),  # d f / d x
                jax.grad(fn, argnums=2),  # d f / d theta
            )

    # Q_d for physical block
    if Q_d_override is not None:
        Q_d_phys = np.asarray(Q_d_override, dtype=np.float64)
    else:
        comp = lib.components[gp_component_idx]
        lmbda0 = float(
            np.mean(np.asarray(param_samples["lambda_samples"])[:, gp_component_idx])
        )
        sigma0 = float(
            np.mean(np.asarray(param_samples["sigma_samples"])[:, gp_component_idx])
        )
        _F, _L, _Q = comp.matrices(jnp.float64(lmbda0), jnp.float64(sigma0))
        _, _Qd = discretize_lti_van_loan(dt, _F, _L, _Q)
        Q_d_phys = np.array(_Qd[:n_x, :n_x], dtype=np.float64)

    # Augmented process noise: GP noise on physical block, Z is static
    Q_aug = np.zeros((aug_dim, aug_dim), dtype=np.float64)
    Q_aug[:n_x, :n_x] = Q_d_phys

    # Initial augmented covariance: phys IC + Z ~ N(0, I_p)
    P_aug = np.zeros((aug_dim, aug_dim), dtype=np.float64)
    if P0_phys is not None:
        P_aug[:n_x, :n_x] = np.asarray(P0_phys, dtype=np.float64)
    P_aug[n_x:, n_x:] = np.eye(p)

    var_state = np.zeros((N, n_x), dtype=np.float64)
    var_derived_lists: Dict[str, np.ndarray] = {}

    _th_jnp = jnp.array(theta_mean)

    for k in range(N):
        var_state[k] = np.diag(P_aug)[:n_x]

        # PSD repair every psd_check_interval steps
        if psd_check_interval > 0 and k % psd_check_interval == 0:
            eigvals = np.linalg.eigvalsh(P_aug)
            if np.any(eigvals < -1e-10):
                P_aug += (-np.min(eigvals) + 1e-12) * np.eye(aug_dim)

        # Optional variance cap — clamps max diagonal to max_var to prevent
        # runaway growth in locally-unstable nonlinear systems (e.g. limit cycles)
        if max_var is not None:
            diag = np.diag(P_aug)
            over = diag > max_var
            if np.any(over):
                scale = np.where(over, np.sqrt(max_var / np.maximum(diag, 1e-30)), 1.0)
                P_aug = scale[:, None] * P_aug * scale[None, :]

        # Derived quantity variances via linearization
        if _grad_derived:
            _x_jnp = jnp.array(trajectory[k])
            for name, (gx_fn, gth_fn) in _grad_derived.items():
                J_x = np.asarray(gx_fn(k, _x_jnp, _th_jnp), dtype=np.float64)
                J_th = np.asarray(gth_fn(k, _x_jnp, _th_jnp), dtype=np.float64)
                J_aug = np.concatenate([J_x, J_th @ sigma_theta])
                if name not in var_derived_lists:
                    var_derived_lists[name] = np.zeros(N, dtype=np.float64)
                var_derived_lists[name][k] = float(J_aug @ P_aug @ J_aug)

        if k < N - 1:
            _x_jnp = jnp.array(trajectory[k])
            g_X = np.asarray(_jac_x(k, _x_jnp, _th_jnp), dtype=np.float64)
            g_th = np.asarray(_jac_theta(k, _x_jnp, _th_jnp), dtype=np.float64)

            A_k = np.zeros((aug_dim, aug_dim), dtype=np.float64)
            A_k[:n_x, :n_x] = g_X
            A_k[:n_x, n_x:] = g_th @ sigma_theta

            # Exact zero-order-hold discrete Lyapunov: P_{k+1} = Phi P Phi^T + Q_aug
            # sla.expm is exact for linear systems; avoids RK4 instability at large |A_k|
            Phi_k = sla.expm(A_k * dt)
            P_aug = Phi_k @ P_aug @ Phi_k.T + Q_aug
            P_aug = 0.5 * (P_aug + P_aug.T)

    std_state = np.sqrt(np.clip(var_state, 0, None))
    std_derived = {
        name: np.sqrt(np.clip(v, 0, None)) for name, v in var_derived_lists.items()
    }

    return {
        "var_state": var_state,
        "std_state": std_state,
        "var_derived": var_derived_lists,
        "std_derived": std_derived,
        "sigma_theta": sigma_theta,
        "Q_aug": Q_aug,
    }
