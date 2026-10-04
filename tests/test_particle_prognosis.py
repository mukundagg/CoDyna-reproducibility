import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from codyna.model.inferrer import crps_ensemble, dplr_ut_uq, particle_rollout_prognosis


def test_crps_ensemble_single_particle_matches_mae():
    samples = np.array([[[1.0], [3.0], [5.0]]])
    truth = np.array([[2.0], [1.0], [4.0]])

    assert crps_ensemble(samples, truth) == np.mean(np.abs(samples[0] - truth))


def test_particle_rollout_linear_step_shape_and_mean():
    def step_fn(k, z, c):
        del k
        return z + c

    out = particle_rollout_prognosis(
        z0_mean=np.array([0.0]),
        P0_z=np.zeros((1, 1)),
        c_mean=np.array([1.0]),
        Sigma_c=np.zeros((1, 1)),
        step_fn=step_fn,
        n_steps=4,
        Q_z=np.zeros((1, 1)),
        n_particles=8,
        seed=0,
    )

    assert out["samples_state"].shape == (8, 4, 1)
    np.testing.assert_allclose(out["mean_state"][:, 0], np.array([0.0, 1.0, 2.0, 3.0]))


def test_particle_rollout_nonlinear_mean_state_is_nominal_not_ensemble():
    def step_fn(k, z, c):
        del k
        return z + c**2

    out = particle_rollout_prognosis(
        z0_mean=np.array([0.0]),
        P0_z=np.zeros((1, 1)),
        c_mean=np.array([1.0]),
        Sigma_c=np.array([[0.25]]),
        step_fn=step_fn,
        n_steps=4,
        Q_z=np.zeros((1, 1)),
        n_particles=2000,
        seed=123,
    )

    expected_nominal = np.array([[0.0], [1.0], [2.0], [3.0]])
    np.testing.assert_allclose(out["mean_state"], expected_nominal)
    assert out["ensemble_mean_state"].shape == out["mean_state"].shape
    assert not np.allclose(out["ensemble_mean_state"], out["mean_state"])


def test_dplr_ut_uq_centers_on_running_ut_mean_not_reference_trajectory():
    def step_fn(k, z, c):
        del k
        return z + c

    out = dplr_ut_uq(
        trajectory=np.zeros((4, 1)),
        step_fn=step_fn,
        c_mean=np.array([1.0]),
        Sigma_c=np.zeros((1, 1)),
        P0_z=np.zeros((1, 1)),
        Q_z=np.zeros((1, 1)),
        rank=1,
    )

    np.testing.assert_allclose(
        out["ut_mean_state"][:, 0], np.array([0.0, 1.0, 2.0, 3.0])
    )
