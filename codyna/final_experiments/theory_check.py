"""Numerical verification of Proposition (Latent observability and variance reduction).

Verifies:
1. Observability-rank identity:
   - Without D (H_obs = [H_q, 0]), rank(O(A_d, H_obs)) <= n_q < n_x and {0} x R^{n_eta} in ker O.
   - With H_tilde = [[H_q, 0], [D_q, D_eta]], when (A_q, H_q) is observable:
       rank(O(A_d, H_tilde)) = n_q + rank(O(A_eta, D_eta)).
2. Exact lower bound on latent variance reduction at every step k >= 1:
       P_{eta, k|k} <= P_{eta, k|k}^{obs} - Delta_k,
   with equality at k = 1, strict trace reduction when D_eta != 0,
   strict Loewner reduction when rank(D_eta) = n_eta,
   and preservation for RTS smoothing and steady-state (k -> inf).

Uses numpy only.
"""

from __future__ import annotations

import numpy as np


def expm_pade(M: np.ndarray) -> np.ndarray:
    """Matrix exponential via scaling and squaring with Taylor/Padé-like series (pure numpy)."""
    norm = np.linalg.norm(M, ord=np.inf)
    s = max(0, int(np.ceil(np.log2(max(norm, 1.0)))) + 2)
    A = M / (2.0**s)
    n = M.shape[0]
    res = np.eye(n, dtype=float)
    term = np.eye(n, dtype=float)
    for k in range(1, 25):
        term = (term @ A) / k
        res = res + term
        if np.linalg.norm(term, ord=np.inf) < 1e-16:
            break
    for _ in range(s):
        res = res @ res
    return res


def matern_sde(nu_half_int: int, lengthscale: float, sigma: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return continuous-time Matérn-(p + 1/2) companion SDE matrices (F, L, q_c).

    Here p = nu_half_int in {0, 1, 2} corresponds to nu in {1/2, 3/2, 5/2}.
    """
    p = nu_half_int
    nu = p + 0.5
    lam = np.sqrt(2.0 * nu) / lengthscale
    d = p + 1
    F = np.zeros((d, d), dtype=float)
    for i in range(d - 1):
        F[i, i + 1] = 1.0
    # Binomial coefficients for (s + lam)^d = sum_{j=0}^d C(d, j) lam^{d-j} s^j
    from math import comb, factorial

    for j in range(d):
        F[d - 1, j] = -comb(d, j) * (lam ** (d - j))
    L = np.zeros((d, 1), dtype=float)
    L[d - 1, 0] = 1.0
    # Spectral density white-noise intensity q_c for half-integer Matérn
    q_c = (
        2.0
        * (sigma**2)
        * (lam ** (2 * p + 1))
        * (factorial(p) ** 2)
        * (4.0**p)
        / factorial(2 * p)
    )
    return F, L, q_c


def van_loan_discretise(F: np.ndarray, L: np.ndarray, q_c: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Discretise d z = F z dt + L dW (spectral density q_c) via Van Loan matrix exponential."""
    n = F.shape[0]
    G = q_c * (L @ L.T)
    M = np.block([[-F, G], [np.zeros((n, n)), F.T]]) * dt
    EM = expm_pade(M)
    A_d = EM[n:, n:].T
    Q_d = A_d @ EM[:n, n:]
    Q_d = 0.5 * (Q_d + Q_d.T)
    return A_d, Q_d


def observability_matrix(A: np.ndarray, C: np.ndarray, steps: int | None = None) -> np.ndarray:
    """Build [C; C A; ...; C A^{steps-1}]."""
    n = A.shape[0]
    if steps is None:
        steps = n
    blocks = []
    CA = C.copy()
    for _ in range(steps):
        blocks.append(CA)
        CA = CA @ A
    return np.vstack(blocks)


def kalman_and_rts_covs(
    A_d: np.ndarray,
    Q_d: np.ndarray,
    H: np.ndarray,
    R: np.ndarray,
    P0: np.ndarray,
    T: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Run Kalman filter and RTS smoother covariance recursions for k = 1..T."""
    n = A_d.shape[0]
    I_n = np.eye(n)
    P_pred: list[np.ndarray] = []
    P_filt: list[np.ndarray] = []

    P_curr = P0.copy()
    for _ in range(T):
        P_m = A_d @ P_curr @ A_d.T + Q_d
        P_m = 0.5 * (P_m + P_m.T)
        S = H @ P_m @ H.T + R
        K = P_m @ H.T @ np.linalg.inv(S)
        # Joseph form for numerical stability
        IKH = I_n - K @ H
        P_p = IKH @ P_m @ IKH.T + K @ R @ K.T
        P_p = 0.5 * (P_p + P_p.T)
        P_pred.append(P_m)
        P_filt.append(P_p)
        P_curr = P_p

    # RTS backward covariance recursion
    P_smooth = [None] * T
    P_smooth[-1] = P_filt[-1].copy()
    for k in range(T - 2, -1, -1):
        G_k = P_filt[k] @ A_d.T @ np.linalg.inv(P_pred[k + 1])
        P_s = P_filt[k] + G_k @ (P_smooth[k + 1] - P_pred[k + 1]) @ G_k.T
        P_smooth[k] = 0.5 * (P_s + P_s.T)

    return P_filt, P_smooth  # type: ignore[return-value]


def solve_discrete_lyapunov(A: np.ndarray, Q: np.ndarray, tol: float = 1e-13, max_iter: int = 5000) -> np.ndarray:
    """Solve Sigma = A Sigma A^T + Q by fixed-point iteration for Schur-stable A."""
    S = Q.copy()
    for _ in range(max_iter):
        S_next = A @ S @ A.T + Q
        if np.linalg.norm(S_next - S, ord=np.inf) < tol:
            return 0.5 * (S_next + S_next.T)
        S = S_next
    raise RuntimeError("Discrete Lyapunov iteration did not converge.")


def check_system(
    name: str,
    A_q: np.ndarray,
    Q_q: np.ndarray,
    A_eta: np.ndarray,
    Q_eta: np.ndarray,
    H_q: np.ndarray,
    R_obs: np.ndarray,
    D_q: np.ndarray,
    D_eta: np.ndarray,
    R_phys: np.ndarray,
    P_q0: np.ndarray,
    P_eta0: np.ndarray,
    T: int = 80,
    check_steady_state: bool = True,
    verbose: bool = True,
) -> None:
    """Verify all claims of the proposition on a given block-diagonal model."""
    n_q = A_q.shape[0]
    n_eta = A_eta.shape[0]
    n_x = n_q + n_eta

    A_d = np.block([[A_q, np.zeros((n_q, n_eta))], [np.zeros((n_eta, n_q)), A_eta]])
    Q_d = np.block([[Q_q, np.zeros((n_q, n_eta))], [np.zeros((n_eta, n_q)), Q_eta]])
    P0 = np.block([[P_q0, np.zeros((n_q, n_eta))], [np.zeros((n_eta, n_q)), P_eta0]])

    H_obs = np.hstack([H_q, np.zeros((H_q.shape[0], n_eta))])
    D = np.hstack([D_q, D_eta])
    H_tilde = np.vstack([H_obs, D])
    R_tilde = np.block(
        [
            [R_obs, np.zeros((R_obs.shape[0], R_phys.shape[1]))],
            [np.zeros((R_phys.shape[0], R_obs.shape[1])), R_phys],
        ]
    )

    # 1. Observability rank checks
    O_obs = observability_matrix(A_d, H_obs)
    O_tilde = observability_matrix(A_d, H_tilde)
    O_q = observability_matrix(A_q, H_q)
    O_eta = observability_matrix(A_eta, D_eta)

    rank_obs = int(np.linalg.matrix_rank(O_obs))
    rank_tilde = int(np.linalg.matrix_rank(O_tilde))
    rank_q = int(np.linalg.matrix_rank(O_q))
    rank_eta = int(np.linalg.matrix_rank(O_eta))

    # Sensor-only cannot observe eta
    assert rank_obs <= n_q < n_x, f"{name}: expected rank(O_obs) <= n_q < n_x"
    assert np.allclose(O_obs[:, n_q:], 0.0, atol=1e-15), f"{name}: eta columns of O_obs must be zero"

    # Necessary condition: full rank of O_tilde implies full rank of O_eta
    if rank_tilde == n_x:
        assert rank_eta == n_eta, f"{name}: rank(O_tilde)=n_x requires rank(O_eta)=n_eta"

    # Exact rank identity when (A_q, H_q) is observable
    if rank_q == n_q:
        assert rank_tilde == n_q + rank_eta, (
            f"{name}: rank(O_tilde)={rank_tilde} != n_q + rank(O_eta)={n_q + rank_eta}"
        )

    # 2. Filtering and RTS smoothing covariance checks
    P_filt_obs, P_smooth_obs = kalman_and_rts_covs(A_d, Q_d, H_obs, R_obs, P0, T)
    P_filt_tilde, P_smooth_tilde = kalman_and_rts_covs(A_d, Q_d, H_tilde, R_tilde, P0, T)

    Sigma_eta_k = P_eta0.copy()
    min_slack_eig = np.inf
    min_delta_eig_all = np.inf
    max_k1_err = 0.0
    max_open_loop_err = 0.0

    rank_D_eta = int(np.linalg.matrix_rank(D_eta))
    D_eta_nonzero = np.linalg.norm(D_eta) > 1e-15

    for k in range(T):
        Sigma_eta_k = A_eta @ Sigma_eta_k @ A_eta.T + Q_eta
        Sigma_eta_k = 0.5 * (Sigma_eta_k + Sigma_eta_k.T)

        P_qq_obs_k = P_filt_obs[k][:n_q, :n_q]
        P_ee_obs_k = P_filt_obs[k][n_q:, n_q:]
        P_ee_tilde_k = P_filt_tilde[k][n_q:, n_q:]
        P_ee_smooth_obs_k = P_smooth_obs[k][n_q:, n_q:]
        P_ee_smooth_tilde_k = P_smooth_tilde[k][n_q:, n_q:]

        # Sensor-only eta covariance matches open-loop recursion (filter & smoother)
        open_err = max(
            float(np.linalg.norm(P_ee_obs_k - Sigma_eta_k, ord=np.inf)),
            float(np.linalg.norm(P_ee_smooth_obs_k - Sigma_eta_k, ord=np.inf)),
        )
        max_open_loop_err = max(max_open_loop_err, open_err)
        assert open_err < 1e-11, f"{name}: open-loop mismatch at k={k+1}: {open_err}"

        # Compute explicit lower bound Delta_k
        S_bound = D_q @ P_qq_obs_k @ D_q.T + D_eta @ Sigma_eta_k @ D_eta.T + R_phys
        Delta_k = Sigma_eta_k @ D_eta.T @ np.linalg.inv(S_bound) @ D_eta @ Sigma_eta_k
        Delta_k = 0.5 * (Delta_k + Delta_k.T)

        # Check Loewner bound: P_ee_obs_k - P_ee_tilde_k - Delta_k >= 0
        slack = P_ee_obs_k - P_ee_tilde_k - Delta_k
        slack = 0.5 * (slack + slack.T)
        min_eig_slack = float(np.min(np.linalg.eigvalsh(slack)))
        min_slack_eig = min(min_slack_eig, min_eig_slack)
        assert min_eig_slack >= -1e-11, f"{name}: bound violated at k={k+1}: min eig = {min_eig_slack}"

        # At k = 1 (index 0), equality holds
        if k == 0:
            max_k1_err = float(np.linalg.norm(slack, ord=np.inf))
            assert max_k1_err < 1e-12, f"{name}: k=1 equality failed: {max_k1_err}"

        # RTS smoother covariance is <= filtering covariance <= P_ee_obs - Delta_k
        smooth_slack = P_ee_tilde_k - P_ee_smooth_tilde_k
        smooth_slack = 0.5 * (smooth_slack + smooth_slack.T)
        assert np.min(np.linalg.eigvalsh(smooth_slack)) >= -1e-11, f"{name}: smoother bound failed at k={k+1}"

        # Strict reduction checks
        min_delta_eig = float(np.min(np.linalg.eigvalsh(Delta_k)))
        min_delta_eig_all = min(min_delta_eig_all, min_delta_eig)
        if D_eta_nonzero:
            assert np.trace(P_ee_tilde_k) < np.trace(P_ee_obs_k), f"{name}: strict trace reduction failed at k={k+1}"
            assert np.trace(P_ee_smooth_tilde_k) < np.trace(P_ee_smooth_obs_k)
        else:
            assert np.allclose(P_ee_tilde_k, P_ee_obs_k, atol=1e-12), f"{name}: expected zero reduction when D_eta=0"

        if rank_D_eta == n_eta:
            assert min_delta_eig > 0.0, f"{name}: Delta_k not PD at k={k+1}"
            diff_k = 0.5 * ((P_ee_obs_k - P_ee_tilde_k) + (P_ee_obs_k - P_ee_tilde_k).T)
            assert np.min(np.linalg.eigvalsh(diff_k)) > 0.0, f"{name}: strict Loewner reduction failed at k={k+1}"

    # 3. Steady-state check
    ss_msg = ""
    if check_steady_state:
        rho_Ad = float(np.max(np.abs(np.linalg.eigvals(A_d))))
        assert rho_Ad < 1.0, f"{name}: A_d not Schur-stable (rho={rho_Ad})"
        Sigma_eta_inf = solve_discrete_lyapunov(A_eta, Q_eta)
        # Run long horizon to reach steady state
        P_filt_obs_ss, _ = kalman_and_rts_covs(A_d, Q_d, H_obs, R_obs, P0, T=400)
        P_filt_tilde_ss, _ = kalman_and_rts_covs(A_d, Q_d, H_tilde, R_tilde, P0, T=400)
        P_qq_obs_inf = P_filt_obs_ss[-1][:n_q, :n_q]
        P_ee_tilde_inf = P_filt_tilde_ss[-1][n_q:, n_q:]
        S_bound_inf = D_q @ P_qq_obs_inf @ D_q.T + D_eta @ Sigma_eta_inf @ D_eta.T + R_phys
        Delta_inf = Sigma_eta_inf @ D_eta.T @ np.linalg.inv(S_bound_inf) @ D_eta @ Sigma_eta_inf
        Delta_inf = 0.5 * (Delta_inf + Delta_inf.T)
        ss_slack = 0.5 * ((Sigma_eta_inf - P_ee_tilde_inf - Delta_inf) + (Sigma_eta_inf - P_ee_tilde_inf - Delta_inf).T)
        assert np.min(np.linalg.eigvalsh(ss_slack)) >= -1e-10, f"{name}: steady-state bound failed"
        if D_eta_nonzero:
            assert np.trace(P_ee_tilde_inf) < np.trace(Sigma_eta_inf)
        if rank_D_eta == n_eta:
            assert np.min(np.linalg.eigvalsh(Delta_inf)) > 0.0
            assert np.min(np.linalg.eigvalsh(Sigma_eta_inf - P_ee_tilde_inf)) > 0.0
        ss_msg = (
            f" | steady-state tr(P_eta): {np.trace(Sigma_eta_inf):.4f} -> {np.trace(P_ee_tilde_inf):.4f}"
            f" (bound <= {np.trace(Sigma_eta_inf - Delta_inf):.4f})"
        )

    if verbose:
        print(
            f"[PASS] {name}: n_q={n_q}, n_eta={n_eta} | "
            f"rank(O_obs)={rank_obs}, rank(O_q)={rank_q}, rank(O_eta)={rank_eta}, rank(O_tilde)={rank_tilde} | "
            f"k=1 eq err={max_k1_err:.2e}, min slack eig={min_slack_eig:.2e}{ss_msg}"
        )


def main() -> None:
    dt = 0.05

    # Case 1: Second-order oscillator (Section 3.1 example)
    # z = [q, q_dot, q_ddot, eta]^T, Matern-5/2 on q, Matern-1/2 on eta
    Fq, Lq, qcq = matern_sde(nu_half_int=2, lengthscale=0.6, sigma=1.0)
    Fe, Le, qce = matern_sde(nu_half_int=0, lengthscale=0.8, sigma=1.5)
    A_q, Q_q = van_loan_discretise(Fq, Lq, qcq, dt)
    A_eta, Q_eta = van_loan_discretise(Fe, Le, qce, dt)
    H_q = np.array([[1.0, 0.0, 0.0]])
    R_obs = np.array([[0.05**2]])
    # m*q_ddot + c*q_dot + k*q + eta = u
    D_q = np.array([[2.0, 0.3, 1.0]])
    D_eta = np.array([[1.0]])
    R_phys = np.array([[0.01**2]])
    P_q0 = solve_discrete_lyapunov(A_q, Q_q)
    P_eta0 = solve_discrete_lyapunov(A_eta, Q_eta)
    check_system(
        "Oscillator (Matern-5/2 q, Matern-1/2 scalar eta)",
        A_q, Q_q, A_eta, Q_eta, H_q, R_obs, D_q, D_eta, R_phys, P_q0, P_eta0,
    )

    # Case 2a: Multi-dimensional latent block (n_eta = 2, Matern-3/2), full-rank D_eta = I_2
    Fe2, Le2, qce2 = matern_sde(nu_half_int=1, lengthscale=0.7, sigma=1.2)
    A_eta2, Q_eta2 = van_loan_discretise(Fe2, Le2, qce2, dt)
    P_eta2_0 = solve_discrete_lyapunov(A_eta2, Q_eta2)
    D_q2a = np.array([[2.0, 0.3, 1.0], [0.5, 1.0, 0.0]])
    D_eta2a = np.eye(2)
    R_phys2a = np.diag([0.02**2, 0.03**2])
    check_system(
        "Matern-3/2 eta (n_eta=2, full-rank D_eta)",
        A_q, Q_q, A_eta2, Q_eta2, H_q, R_obs, D_q2a, D_eta2a, R_phys2a, P_q0, P_eta2_0,
    )

    # Case 2b: Multi-dimensional latent block (n_eta = 2, Matern-3/2), rank-1 D_eta = [1, 0] (still observable)
    D_eta2b = np.array([[1.0, 0.0]])
    check_system(
        "Matern-3/2 eta (n_eta=2, rank-1 observable D_eta)",
        A_q, Q_q, A_eta2, Q_eta2, H_q, R_obs, D_q, D_eta2b, R_phys, P_q0, P_eta2_0,
    )

    # Case 2c: Unobservable eta (D_eta = 0) -> rank(O_tilde) = n_q, zero variance reduction
    D_eta_zero = np.array([[0.0]])
    check_system(
        "Unobservable scalar eta (D_eta = 0)",
        A_q, Q_q, A_eta, Q_eta, H_q, R_obs, D_q, D_eta_zero, R_phys, P_q0, P_eta0,
    )

    # Case 2d: Partially observable 2D latent block (decoupled A_eta, D_eta = [1, 0]) -> rank(O_tilde) = n_q + 1
    A_eta_dec = np.diag([0.9, 0.8])
    Q_eta_dec = np.diag([0.2, 0.3])
    P_eta_dec0 = solve_discrete_lyapunov(A_eta_dec, Q_eta_dec)
    check_system(
        "Partially observable 2D eta (rank(O_eta)=1)",
        A_q, Q_q, A_eta_dec, Q_eta_dec, H_q, R_obs, D_q, np.array([[1.0, 0.0]]), R_phys, P_q0, P_eta_dec0,
    )

    # Case 3: Randomized stress test (20 random stable block-diagonal models)
    rng = np.random.default_rng(2026)
    n_random = 20
    for idx in range(n_random):
        n_q = int(rng.integers(2, 5))
        n_eta = int(rng.integers(1, 4))
        p = int(rng.integers(1, n_q + 1))
        q = int(rng.integers(1, n_eta + 2))

        # Construct random Schur-stable invertible A_q, A_eta via continuous Hurwitz drift
        M_q = rng.normal(size=(n_q, n_q))
        F_q_r = M_q - (np.max(np.real(np.linalg.eigvals(M_q))) + 0.5) * np.eye(n_q)
        A_q_r = expm_pade(F_q_r * 0.1)

        M_e = rng.normal(size=(n_eta, n_eta))
        F_e_r = M_e - (np.max(np.real(np.linalg.eigvals(M_e))) + 0.5) * np.eye(n_eta)
        A_e_r = expm_pade(F_e_r * 0.1)

        B_q = rng.normal(size=(n_q, n_q))
        Q_q_r = 0.05 * (B_q @ B_q.T + 0.1 * np.eye(n_q))
        B_e = rng.normal(size=(n_eta, n_eta))
        Q_e_r = 0.05 * (B_e @ B_e.T + 0.1 * np.eye(n_eta))

        H_q_r = rng.normal(size=(p, n_q))
        D_q_r = rng.normal(size=(q, n_q))
        D_e_r = rng.normal(size=(q, n_eta))
        if idx % 5 == 0:
            # Force rank-deficient D_eta on some trials
            D_e_r[:, -1] = 0.0

        C_obs = rng.normal(size=(p, p))
        R_obs_r = 0.02 * (C_obs @ C_obs.T + np.eye(p))
        C_phys = rng.normal(size=(q, q))
        R_phys_r = 0.01 * (C_phys @ C_phys.T + np.eye(q))

        P_q0_r = solve_discrete_lyapunov(A_q_r, Q_q_r)
        P_e0_r = solve_discrete_lyapunov(A_e_r, Q_e_r)

        check_system(
            f"Random-{idx+1}",
            A_q_r, Q_q_r, A_e_r, Q_e_r, H_q_r, R_obs_r, D_q_r, D_e_r, R_phys_r, P_q0_r, P_e0_r,
            T=40,
            check_steady_state=(idx < 5),
            verbose=False,
        )

    print(f"[PASS] Randomized stress test: all {n_random} trials verified (rank identity, bound, strict reduction).")


if __name__ == "__main__":
    main()
