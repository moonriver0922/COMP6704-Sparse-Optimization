"""Solvers for L1-regularized least squares (LASSO)."""

import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from src.objectives import compute_lipschitz_lasso, lasso_objective, soft_threshold


def subgradient_lasso(A, b, lam, max_iter=800, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_lasso(A)
    alpha0 = 1.0 / L
    x = np.zeros(d)
    x_best = x.copy()
    best_obj = lasso_objective(A, b, x, lam)
    objs = [best_obj]
    times = [0.0]
    t0 = time.perf_counter()

    for k in range(max_iter):
        grad = (A.T @ (A @ x - b)) / n
        subg = grad + lam * np.sign(x)
        x = x - (alpha0 / np.sqrt(k + 1.0)) * subg
        obj = lasso_objective(A, b, x, lam)
        if obj < best_obj:
            best_obj = obj
            x_best = x.copy()
        objs.append(best_obj)
        times.append(time.perf_counter() - t0)
    return x_best, np.array(objs), np.array(times)


def ista_lasso(A, b, lam, max_iter=800, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_lasso(A)
    step = 1.0 / L
    x = np.zeros(d)
    objs = [lasso_objective(A, b, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        grad = (A.T @ (A @ x - b)) / n
        x = soft_threshold(x - step * grad, step * lam)
        objs.append(lasso_objective(A, b, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def fista_lasso(A, b, lam, max_iter=800, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_lasso(A)
    step = 1.0 / L
    x = np.zeros(d)
    y = x.copy()
    t = 1.0
    objs = [lasso_objective(A, b, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        grad = (A.T @ (A @ y - b)) / n
        x_next = soft_threshold(y - step * grad, step * lam)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
        objs.append(lasso_objective(A, b, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def ccd_lasso(A, b, lam, max_iter=800):
    """Cyclic Coordinate Descent with incremental residual maintenance."""
    n, d = A.shape
    x = np.zeros(d)
    r = -b.copy()
    col_norms_sq = np.sum(A * A, axis=0) / n

    objs = [lasso_objective(A, b, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        for j in range(d):
            aj = A[:, j]
            old_xj = x[j]
            g_j = np.dot(aj, r) / n
            z_j = old_xj - g_j / col_norms_sq[j]
            new_xj = np.sign(z_j) * max(abs(z_j) - lam / col_norms_sq[j], 0.0)
            diff = new_xj - old_xj
            if diff != 0.0:
                x[j] = new_xj
                r += diff * aj
        objs.append(0.5 * np.dot(r, r) / n + lam * float(np.sum(np.abs(x))))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def admm_lasso(A, b, lam, rho=1.0, max_iter=800):
    """ADMM with pre-computed Cholesky factorization."""
    n, d = A.shape
    x = np.zeros(d)
    z = np.zeros(d)
    u = np.zeros(d)
    objs = [lasso_objective(A, b, z, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    Atb = (A.T @ b) / n
    M = (A.T @ A) / n + rho * np.eye(d)
    c_fac = cho_factor(M, lower=True)

    for _ in range(max_iter):
        rhs = Atb + rho * (z - u)
        x = cho_solve(c_fac, rhs)
        z = soft_threshold(x + u, lam / rho)
        u = u + x - z
        objs.append(lasso_objective(A, b, z, lam))
        times.append(time.perf_counter() - t0)
    return z, np.array(objs), np.array(times)


def ar_fista_lasso(
    A,
    b,
    lam,
    max_iter=800,
    eta=1.5,
    restart_mode="gradient",
    use_backtracking=True,
    L_fixed=None,
):
    """Adaptive-Restart FISTA for LASSO with optional local Lipschitz backtracking."""
    n, d = A.shape
    if use_backtracking:
        v = np.ones(d) / np.sqrt(d)
        for _ in range(5):
            v = A.T @ (A @ v) / n
            v /= (np.linalg.norm(v) + 1e-12)
        L_k = max(0.5 * float(np.dot(v, A.T @ (A @ v) / n)), 1e-3)
    else:
        L_k = L_fixed if L_fixed is not None else compute_lipschitz_lasso(A)

    x = np.zeros(d)
    y = x.copy()
    t = 1.0
    restarts = 0

    prev_obj = lasso_objective(A, b, x, lam)
    objs = [prev_obj]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        ry = A @ y - b
        fy = 0.5 * np.dot(ry, ry) / n
        grad = (A.T @ ry) / n

        if use_backtracking:
            L_k = max(L_k / 1.15, 1e-6)
            while True:
                step = 1.0 / L_k
                x_next = soft_threshold(y - step * grad, step * lam)
                diff = x_next - y
                rx = A @ x_next - b
                fx = 0.5 * np.dot(rx, rx) / n
                quad = fy + np.dot(grad, diff) + 0.5 * L_k * np.dot(diff, diff)
                if fx <= quad + 1e-12:
                    break
                L_k *= eta
            cur_obj = fx + lam * float(np.sum(np.abs(x_next)))
        else:
            step = 1.0 / L_k
            x_next = soft_threshold(y - step * grad, step * lam)
            cur_obj = lasso_objective(A, b, x_next, lam)

        do_restart = False
        if restart_mode == "gradient":
            do_restart = float(np.dot(y - x_next, x_next - x)) > 0.0
        elif restart_mode == "function":
            do_restart = cur_obj > prev_obj + 1e-15

        if do_restart:
            t_next = 1.0
            y = x_next.copy()
            restarts += 1
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * (x_next - x)

        x = x_next
        t = t_next
        prev_obj = cur_obj
        objs.append(cur_obj)
        times.append(time.perf_counter() - t0)

    return x, np.array(objs), np.array(times), restarts
