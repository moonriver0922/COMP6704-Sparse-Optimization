"""
COMP 6704: Advanced Topics in Optimization — Individual Assignment
Comparative Study and Adaptive-Restart Acceleration of First-Order and
Splitting Methods for L1-Regularized Sparse Optimization.

Benchmarks:
  1. LASSO across conditioning & scale regimes (well-conditioned, ill-conditioned, large-scale)
  2. L1-regularized logistic regression (non-quadratic smooth loss)
  3. Dimensionality scaling (d = 200, 500, 1000, 1500)
  4. Regularization-path stability, ADMM penalty sensitivity, and restart ablation
  5. Finite-budget 1D compressed sensing sparse signal recovery

Usage:
    python3 run_experiments.py
"""

import json
import os
import time
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def soft_threshold(v: np.ndarray, tau: float) -> np.ndarray:
    """Proximal operator for tau * ||x||_1."""
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0.0)


def lasso_objective(A: np.ndarray, b: np.ndarray, x: np.ndarray, lam: float) -> float:
    n = A.shape[0]
    r = A @ x - b
    return 0.5 * np.dot(r, r) / n + lam * np.sum(np.abs(x))


def logistic_loss_and_grad(A: np.ndarray, y: np.ndarray, x: np.ndarray):
    """Smooth part f(x) = (1/n) sum log(1 + exp(-y_i a_i^T x)) and its gradient."""
    n = A.shape[0]
    z = y * (A @ x)
    loss = np.mean(np.logaddexp(0.0, -z))
    prob = np.where(z >= 0, np.exp(-z) / (1.0 + np.exp(-z)), 1.0 / (1.0 + np.exp(z)))
    grad = -(A.T @ (y * prob)) / n
    return float(loss), grad


def logistic_objective(A: np.ndarray, y: np.ndarray, x: np.ndarray, lam: float) -> float:
    loss, _ = logistic_loss_and_grad(A, y, x)
    return loss + lam * float(np.sum(np.abs(x)))


def compute_lipschitz_lasso(A: np.ndarray) -> float:
    n = A.shape[0]
    s_max = np.linalg.norm(A, ord=2)
    return (s_max ** 2) / n


def compute_lipschitz_logistic(A: np.ndarray) -> float:
    """Global Lipschitz upper bound L = ||A||_2^2 / (4n) for logistic loss."""
    n = A.shape[0]
    s_max = np.linalg.norm(A, ord=2)
    return (s_max ** 2) / (4.0 * n)


def generate_correlated_design(rng, n: int, d: int, rho_corr: float):
    if rho_corr > 0.0:
        A = np.empty((n, d), dtype=np.float64)
        A[:, 0] = rng.standard_normal(n)
        scale = np.sqrt(1.0 - rho_corr ** 2)
        for j in range(1, d):
            A[:, j] = rho_corr * A[:, j - 1] + scale * rng.standard_normal(n)
    else:
        A = rng.standard_normal((n, d))
    A -= A.mean(axis=0, keepdims=True)
    A /= (A.std(axis=0, keepdims=True) + 1e-12)
    return A


def generate_lasso_data(n: int, d: int, s: int, rho_corr: float = 0.0, noise_std: float = 0.15, seed: int = 42):
    rng = np.random.default_rng(seed)
    A = generate_correlated_design(rng, n, d, rho_corr)
    x_true = np.zeros(d)
    support = rng.choice(d, size=s, replace=False)
    x_true[support] = rng.choice([-1.0, 1.0], size=s) * rng.uniform(0.8, 2.0, size=s)
    b = A @ x_true + noise_std * rng.standard_normal(n)

    A_test = generate_correlated_design(rng, max(200, n // 3), d, rho_corr)
    b_test = A_test @ x_true + noise_std * rng.standard_normal(A_test.shape[0])
    lam_max = float(np.max(np.abs(A.T @ b)) / n)
    return A, b, x_true, A_test, b_test, lam_max


def generate_logistic_data(n: int, d: int, s: int, rho_corr: float = 0.8, seed: int = 2026):
    rng = np.random.default_rng(seed)
    A = generate_correlated_design(rng, n, d, rho_corr)
    x_true = np.zeros(d)
    support = rng.choice(d, size=s, replace=False)
    x_true[support] = rng.choice([-1.0, 1.0], size=s) * rng.uniform(0.6, 1.5, size=s)
    logits = A @ x_true
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = np.where(rng.uniform(size=n) < probs, 1.0, -1.0)

    A_test = generate_correlated_design(rng, n // 2, d, rho_corr)
    probs_test = 1.0 / (1.0 + np.exp(-(A_test @ x_true)))
    y_test = np.where(rng.uniform(size=A_test.shape[0]) < probs_test, 1.0, -1.0)
    lam_max = float(np.max(np.abs(A.T @ (0.5 * y))) / n)
    return A, y, x_true, A_test, y_test, lam_max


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
    """Cyclic Coordinate Descent with incremental residual maintenance (Friedman et al., 2010)."""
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
        objs.append(0.5 * np.dot(r, r) / n + lam * np.sum(np.abs(x)))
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


def ar_fista_lasso(A, b, lam, max_iter=800, eta=1.5, restart_mode="gradient", use_backtracking=True, L_fixed=None):
    """Adaptive-Restart FISTA for LASSO. restart_mode in {'gradient', 'function', 'none'}."""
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


def subgradient_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    alpha0 = 1.0 / L
    x = np.zeros(d)
    x_best = x.copy()
    best_obj = logistic_objective(A, y, x, lam)
    objs = [best_obj]
    times = [0.0]
    t0 = time.perf_counter()

    for k in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, x)
        x = x - (alpha0 / np.sqrt(k + 1.0)) * (grad + lam * np.sign(x))
        obj = logistic_objective(A, y, x, lam)
        if obj < best_obj:
            best_obj = obj
            x_best = x.copy()
        objs.append(best_obj)
        times.append(time.perf_counter() - t0)
    return x_best, np.array(objs), np.array(times)


def ista_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    step = 1.0 / L
    x = np.zeros(d)
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, x)
        x = soft_threshold(x - step * grad, step * lam)
        objs.append(logistic_objective(A, y, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def fista_logistic(A, y, lam, max_iter=600, L=None):
    n, d = A.shape
    if L is None:
        L = compute_lipschitz_logistic(A)
    step = 1.0 / L
    x = np.zeros(d)
    yk = x.copy()
    t = 1.0
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        _, grad = logistic_loss_and_grad(A, y, yk)
        x_next = soft_threshold(yk - step * grad, step * lam)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        yk = x_next + ((t - 1.0) / t_next) * (x_next - x)
        x = x_next
        t = t_next
        objs.append(logistic_objective(A, y, x, lam))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times)


def ar_fista_logistic(A, y, lam, max_iter=600, eta=1.5):
    n, d = A.shape
    v = np.ones(d) / np.sqrt(d)
    for _ in range(5):
        v = A.T @ (A @ v) / n
        v /= (np.linalg.norm(v) + 1e-12)
    L_k = max(0.125 * float(np.dot(v, A.T @ (A @ v) / n)), 1e-3)

    x = np.zeros(d)
    yk = x.copy()
    t = 1.0
    restarts = 0
    objs = [logistic_objective(A, y, x, lam)]
    times = [0.0]
    t0 = time.perf_counter()

    for _ in range(max_iter):
        fy, grad = logistic_loss_and_grad(A, y, yk)
        L_k = max(L_k / 1.15, 1e-6)
        while True:
            step = 1.0 / L_k
            x_next = soft_threshold(yk - step * grad, step * lam)
            diff = x_next - yk
            fx, _ = logistic_loss_and_grad(A, y, x_next)
            quad = fy + np.dot(grad, diff) + 0.5 * L_k * np.dot(diff, diff)
            if fx <= quad + 1e-12:
                break
            L_k *= eta

        if float(np.dot(yk - x_next, x_next - x)) > 0.0:
            t_next = 1.0
            yk = x_next.copy()
            restarts += 1
        else:
            t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            yk = x_next + ((t - 1.0) / t_next) * (x_next - x)

        x = x_next
        t = t_next
        objs.append(fx + lam * float(np.sum(np.abs(x))))
        times.append(time.perf_counter() - t0)
    return x, np.array(objs), np.array(times), restarts


def iters_to_tol(objs, f_star, tol=1e-6):
    idx = np.where(objs - f_star <= tol)[0]
    return int(idx[0]) if len(idx) > 0 else None


def support_f1(x_hat, x_true, thresh=1e-3):
    pred = np.abs(x_hat) > thresh
    true = np.abs(x_true) > thresh
    tp = int(np.sum(pred & true))
    fp = int(np.sum(pred & ~true))
    fn = int(np.sum(~pred & true))
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return float(2 * prec * rec / (prec + rec))


def run_lasso_benchmark(name, A, b, x_true, A_test, b_test, lam, max_iter=600, admm_rho=1.0, include_ccd=True):
    L_exact = compute_lipschitz_lasso(A)
    _, objs_star, _, _ = ar_fista_lasso(A, b, lam, max_iter=2500)
    f_star = float(objs_star[-1])

    methods = [
        ("SubGD", lambda: subgradient_lasso(A, b, lam, max_iter=max_iter, L=L_exact)),
        ("ISTA", lambda: ista_lasso(A, b, lam, max_iter=max_iter, L=L_exact)),
        ("FISTA", lambda: fista_lasso(A, b, lam, max_iter=max_iter, L=L_exact)),
    ]
    if include_ccd:
        methods.append(("CCD", lambda: ccd_lasso(A, b, lam, max_iter=max_iter)))
    methods.extend([
        ("ADMM", lambda: admm_lasso(A, b, lam, rho=admm_rho, max_iter=max_iter)),
        ("AR-FISTA", lambda: ar_fista_lasso(A, b, lam, max_iter=max_iter)),
    ])

    results = {}
    curves = {}
    for m_name, fn in methods:
        out = fn()
        if m_name == "AR-FISTA":
            x_hat, objs, times, restarts = out
        else:
            x_hat, objs, times = out
            restarts = None

        gap = np.maximum(objs - f_star, 1e-16)
        it_tol = iters_to_tol(objs, f_star, tol=1e-6)
        time_tol = float(times[it_tol] * 1000.0) if it_tol is not None else None
        results[m_name] = {
            "iters_to_1e-6": it_tol,
            "time_to_1e-6_ms": round(time_tol, 2) if time_tol is not None else None,
            "final_gap": float(gap[-1]),
            "test_mse": round(float(np.mean((A_test @ x_hat - b_test) ** 2)), 4),
            "nnz": int(np.sum(np.abs(x_hat) > 1e-3)),
            "support_f1": round(support_f1(x_hat, x_true), 4),
            "restarts": restarts,
        }
        curves[m_name] = {"gap": gap, "times_ms": times * 1000.0}

    svals = np.linalg.svd(A, compute_uv=False)
    kappa = float((svals[0] / max(svals[-1], 1e-12)) ** 2)
    return {
        "name": name, "n": int(A.shape[0]), "d": int(A.shape[1]),
        "lam": round(float(lam), 5), "f_star": round(f_star, 6),
        "kappa": round(kappa, 2), "metrics": results,
    }, curves


COLORS = {
    "SubGD": "#7F8C8D",
    "ISTA": "#E67E22",
    "FISTA": "#2980B9",
    "CCD": "#16A085",
    "ADMM": "#8E44AD",
    "AR-FISTA": "#C0392B",
}
LINESTYLES = {
    "SubGD": ":",
    "ISTA": "--",
    "FISTA": "-.",
    "CCD": (0, (5, 2)),
    "ADMM": (0, (3, 1, 1, 1)),
    "AR-FISTA": "-",
}
LINEWIDTHS = {
    "SubGD": 1.5,
    "ISTA": 1.7,
    "FISTA": 1.7,
    "CCD": 1.7,
    "ADMM": 1.8,
    "AR-FISTA": 2.3,
}


def setup_plot_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def plot_lasso_convergence(curves_ill, curves_large, out_path):
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), dpi=300)

    for m_name in curves_ill:
        axes[0, 0].semilogy(curves_ill[m_name]["gap"], label=m_name,
                            color=COLORS[m_name], linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])
        axes[0, 1].semilogy(curves_ill[m_name]["times_ms"], curves_ill[m_name]["gap"], label=m_name,
                            color=COLORS[m_name], linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])

    axes[0, 0].set_title(r"(a) Ill-Conditioned LASSO ($n=600, d=500$): Iterations")
    axes[0, 0].set_xlabel("Iteration $k$")
    axes[0, 0].set_ylabel(r"$F(x^k) - F^*$")
    axes[0, 0].set_ylim(1e-12, 1e2)
    axes[0, 0].set_xlim(0, 500)

    axes[0, 1].set_title(r"(b) Ill-Conditioned LASSO ($n=600, d=500$): Wall-Clock Time")
    axes[0, 1].set_xlabel("Wall-Clock Time (ms)")
    axes[0, 1].set_ylabel(r"$F(x^k) - F^*$")
    axes[0, 1].set_ylim(1e-12, 1e2)
    axes[0, 1].set_xlim(0, 140)

    for m_name in curves_large:
        axes[1, 0].semilogy(curves_large[m_name]["gap"], label=m_name,
                            color=COLORS[m_name], linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])
        axes[1, 1].semilogy(curves_large[m_name]["times_ms"], curves_large[m_name]["gap"], label=m_name,
                            color=COLORS[m_name], linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])

    axes[1, 0].set_title(r"(c) Large-Scale LASSO ($n=2000, d=1000$): Iterations")
    axes[1, 0].set_xlabel("Iteration $k$")
    axes[1, 0].set_ylabel(r"$F(x^k) - F^*$")
    axes[1, 0].set_ylim(1e-12, 1e2)
    axes[1, 0].set_xlim(0, 400)

    axes[1, 1].set_title(r"(d) Large-Scale LASSO ($n=2000, d=1000$): Wall-Clock Time")
    axes[1, 1].set_xlabel("Wall-Clock Time (ms)")
    axes[1, 1].set_ylabel(r"$F(x^k) - F^*$")
    axes[1, 1].set_ylim(1e-12, 1e2)
    axes[1, 1].set_xlim(0, 500)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=True,
               facecolor="white", edgecolor="#DDDDDD", bbox_to_anchor=(0.5, 1.01))
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_logistic_and_scaling(curves_log, dims, scaling_times, out_path):
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=300)

    for m_name in ["SubGD", "ISTA", "FISTA", "AR-FISTA"]:
        axes[0].semilogy(curves_log[m_name]["gap"], label=m_name,
                         color=COLORS[m_name], linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])
    axes[0].set_title(r"(a) $\ell_1$-Logistic Regression ($n=1500, d=400$)")
    axes[0].set_xlabel("Iteration $k$")
    axes[0].set_ylabel(r"$F(x^k) - F^*$")
    axes[0].set_ylim(1e-11, 1e0)
    axes[0].set_xlim(0, 400)
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD")

    for m_name in ["FISTA", "ADMM", "AR-FISTA"]:
        axes[1].plot(dims, scaling_times[m_name], marker="o", markersize=5.5,
                     label=m_name, color=COLORS[m_name],
                     linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])
    axes[1].set_title(r"(b) Runtime Scaling with Dimension $d$ ($n=1000, \epsilon=10^{-5}$)")
    axes[1].set_xlabel("Feature Dimension $d$")
    axes[1].set_ylabel("Wall-Clock Time to Convergence (ms)")
    axes[1].set_yscale("log")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_sensitivity_and_ablation(lam_ratios, lam_iters, rho_vals, rho_iters, ar_ref, ablation_curves, out_path):
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.5), dpi=300)

    for m_name in ["ISTA", "FISTA", "ADMM", "AR-FISTA"]:
        axes[0].plot(lam_ratios, lam_iters[m_name], marker="o", markersize=4.5,
                     label=m_name, color=COLORS[m_name],
                     linestyle=LINESTYLES[m_name], linewidth=LINEWIDTHS[m_name])
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title(r"(a) Regularization Ratio $\lambda/\lambda_{\max}$")
    axes[0].set_xlabel(r"$\lambda / \lambda_{\max}$")
    axes[0].set_ylabel(r"Iterations ($\epsilon = 10^{-6}$)")
    axes[0].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)

    axes[1].plot(rho_vals, rho_iters, marker="s", markersize=4.5, color=COLORS["ADMM"],
                 linewidth=1.9, label=r"ADMM ($\rho$)")
    axes[1].axhline(ar_ref, color=COLORS["AR-FISTA"], linestyle="--",
                    linewidth=1.9, label=f"AR-FISTA ({ar_ref})")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title(r"(b) ADMM Penalty $\rho$ Sensitivity")
    axes[1].set_xlabel(r"Penalty $\rho$")
    axes[1].set_ylabel(r"Iterations ($\epsilon = 10^{-6}$)")
    axes[1].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.5)

    ab_styles = {
        "FISTA (fixed L)": ("#2980B9", "-."),
        "FISTA + Backtrack": ("#27AE60", "--"),
        "Func-Restart FISTA": ("#D35400", (0, (3, 1, 1, 1))),
        "AR-FISTA (Grad-Restart)": ("#C0392B", "-"),
    }
    for label, gap in ablation_curves.items():
        c, ls = ab_styles[label]
        axes[2].semilogy(gap, label=label, color=c, linestyle=ls, linewidth=1.9 if "AR-FISTA" in label else 1.6)
    axes[2].set_title("(c) Restart & Backtracking Ablation")
    axes[2].set_xlabel("Iteration $k$")
    axes[2].set_ylabel(r"$F(x^k) - F^*$")
    axes[2].set_xlim(0, 320)
    axes[2].set_ylim(1e-12, 1e2)
    axes[2].legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.2)

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def plot_signal_recovery(x_true, recoveries, mses, out_path):
    setup_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 4.8), dpi=300, sharex=True, sharey=True)
    panel_methods = [("ISTA", axes[0, 0]), ("FISTA", axes[0, 1]),
                     ("ADMM", axes[1, 0]), ("AR-FISTA", axes[1, 1])]
    idx = np.arange(len(x_true))

    for m_name, ax in panel_methods:
        x_hat = recoveries[m_name]
        ax.stem(idx, x_true, linefmt="#BDC3C7", markerfmt="o", basefmt=" ", label="Ground Truth")
        ax.plot(idx, x_hat, color=COLORS[m_name], linewidth=1.3, alpha=0.92, label=f"{m_name}")
        ax.set_title(f"{m_name} (K=50, MSE = {mses[m_name]:.2e})")
        ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
        ax.set_ylim(-2.5, 2.5)

    axes[1, 0].set_xlabel("Coordinate Index $j$")
    axes[1, 1].set_xlabel("Coordinate Index $j$")
    axes[0, 0].set_ylabel("Amplitude $x_j$")
    axes[1, 0].set_ylabel("Amplitude $x_j$")

    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def main():
    out_dir = os.path.dirname(os.path.abspath(__file__))

    A_w, b_w, x_w, At_w, bt_w, lmax_w = generate_lasso_data(600, 200, 25, rho_corr=0.0, noise_std=0.15, seed=42)
    res_well, _ = run_lasso_benchmark("Well-Conditioned", A_w, b_w, x_w, At_w, bt_w, 0.08 * lmax_w, max_iter=500)

    A_i, b_i, x_i, At_i, bt_i, lmax_i = generate_lasso_data(600, 500, 30, rho_corr=0.85, noise_std=0.15, seed=101)
    lam_i = 0.05 * lmax_i
    res_ill, curves_ill = run_lasso_benchmark("Ill-Conditioned", A_i, b_i, x_i, At_i, bt_i, lam_i, max_iter=800)

    A_l, b_l, x_l, At_l, bt_l, lmax_l = generate_lasso_data(2000, 1000, 50, rho_corr=0.80, noise_std=0.15, seed=303)
    res_large, curves_large = run_lasso_benchmark(
        "Large-Scale", A_l, b_l, x_l, At_l, bt_l, 0.05 * lmax_l, max_iter=500, include_ccd=False
    )

    plot_lasso_convergence(curves_ill, curves_large, os.path.join(out_dir, "fig1_lasso_convergence.pdf"))

    A_lg, y_lg, x_lg, At_lg, yt_lg, lmax_lg = generate_logistic_data(1500, 400, 30, rho_corr=0.80, seed=2026)
    lam_lg = 0.05 * lmax_lg
    L_lg = compute_lipschitz_logistic(A_lg)
    _, objs_lg_star, _, _ = ar_fista_logistic(A_lg, y_lg, lam_lg, max_iter=2000)
    f_lg_star = float(objs_lg_star[-1])

    res_log = {}
    curves_log = {}
    for m_name, fn in [
        ("SubGD", lambda: subgradient_logistic(A_lg, y_lg, lam_lg, max_iter=500, L=L_lg)),
        ("ISTA", lambda: ista_logistic(A_lg, y_lg, lam_lg, max_iter=500, L=L_lg)),
        ("FISTA", lambda: fista_logistic(A_lg, y_lg, lam_lg, max_iter=500, L=L_lg)),
        ("AR-FISTA", lambda: ar_fista_logistic(A_lg, y_lg, lam_lg, max_iter=500)),
    ]:
        out = fn()
        x_hat, objs, times = out[0], out[1], out[2]
        restarts = out[3] if m_name == "AR-FISTA" else None
        gap = np.maximum(objs - f_lg_star, 1e-16)
        it = iters_to_tol(objs, f_lg_star, tol=1e-6)
        t_tol = float(times[it] * 1000.0) if it is not None else None
        acc = float(np.mean(np.sign(At_lg @ x_hat) == yt_lg))
        res_log[m_name] = {
            "iters_to_1e-6": it,
            "time_to_1e-6_ms": round(t_tol, 2) if t_tol is not None else None,
            "final_gap": float(gap[-1]),
            "test_acc": round(acc * 100.0, 2),
            "nnz": int(np.sum(np.abs(x_hat) > 1e-3)),
            "support_f1": round(support_f1(x_hat, x_lg), 4),
            "restarts": restarts,
        }
        curves_log[m_name] = {"gap": gap, "times_ms": times * 1000.0}

    dims = [200, 500, 1000, 1500]
    scaling_times = {"FISTA": [], "ADMM": [], "AR-FISTA": []}
    for d_cur in dims:
        A_s, b_s, _, _, _, lmax_s = generate_lasso_data(1000, d_cur, 25, rho_corr=0.75, noise_std=0.15, seed=55 + d_cur)
        lam_s = 0.08 * lmax_s
        L_s = compute_lipschitz_lasso(A_s)
        _, objs_ref_s, _, _ = ar_fista_lasso(A_s, b_s, lam_s, max_iter=1500)
        f_ref_s = float(objs_ref_s[-1])

        for m_name, fn in [
            ("FISTA", lambda: fista_lasso(A_s, b_s, lam_s, max_iter=600, L=L_s)),
            ("ADMM", lambda: admm_lasso(A_s, b_s, lam_s, rho=1.0, max_iter=600)),
            ("AR-FISTA", lambda: ar_fista_lasso(A_s, b_s, lam_s, max_iter=600)),
        ]:
            out = fn()
            objs, times = out[1], out[2]
            it = iters_to_tol(objs, f_ref_s, tol=1e-5)
            t_ms = float(times[it] * 1000.0) if it is not None else float(times[-1] * 1000.0)
            scaling_times[m_name].append(round(t_ms, 2))

    plot_logistic_and_scaling(curves_log, dims, scaling_times, os.path.join(out_dir, "fig2_logistic_and_scaling.pdf"))

    lam_ratios = [0.02, 0.05, 0.10, 0.20, 0.40]
    lam_iters = {m: [] for m in ["ISTA", "FISTA", "ADMM", "AR-FISTA"]}
    L_i = compute_lipschitz_lasso(A_i)
    for ratio in lam_ratios:
        lam_cur = ratio * lmax_i
        _, objs_ref, _, _ = ar_fista_lasso(A_i, b_i, lam_cur, max_iter=2500)
        f_ref = float(objs_ref[-1])
        for m_name, fn in [
            ("ISTA", lambda: ista_lasso(A_i, b_i, lam_cur, max_iter=1500, L=L_i)),
            ("FISTA", lambda: fista_lasso(A_i, b_i, lam_cur, max_iter=1500, L=L_i)),
            ("ADMM", lambda: admm_lasso(A_i, b_i, lam_cur, rho=1.0, max_iter=1500)),
            ("AR-FISTA", lambda: ar_fista_lasso(A_i, b_i, lam_cur, max_iter=1500)),
        ]:
            it = iters_to_tol(fn()[1], f_ref, tol=1e-6)
            lam_iters[m_name].append(it if it is not None else 1500)

    rho_vals = [0.02, 0.1, 0.5, 1.0, 2.5, 10.0, 30.0]
    rho_iters = []
    _, objs_ref_i, _, _ = ar_fista_lasso(A_i, b_i, lam_i, max_iter=2500)
    f_ref_i = float(objs_ref_i[-1])
    for rho in rho_vals:
        it = iters_to_tol(admm_lasso(A_i, b_i, lam_i, rho=rho, max_iter=2000)[1], f_ref_i, tol=1e-6)
        rho_iters.append(it if it is not None else 2000)

    ablation_specs = [
        ("FISTA (fixed L)", lambda: ar_fista_lasso(A_i, b_i, lam_i, max_iter=400, restart_mode="none", use_backtracking=False, L_fixed=L_i)),
        ("FISTA + Backtrack", lambda: ar_fista_lasso(A_i, b_i, lam_i, max_iter=400, restart_mode="none", use_backtracking=True)),
        ("Func-Restart FISTA", lambda: ar_fista_lasso(A_i, b_i, lam_i, max_iter=400, restart_mode="function", use_backtracking=True)),
        ("AR-FISTA (Grad-Restart)", lambda: ar_fista_lasso(A_i, b_i, lam_i, max_iter=400, restart_mode="gradient", use_backtracking=True)),
    ]
    ablation_summary = {}
    ablation_curves = {}
    for label, fn in ablation_specs:
        _, objs, times, restarts = fn()
        gap = np.maximum(objs - f_ref_i, 1e-16)
        it = iters_to_tol(objs, f_ref_i, tol=1e-6)
        ablation_summary[label] = {
            "iters_to_1e-6": it,
            "time_to_1e-6_ms": round(float(times[it] * 1000.0), 2) if it is not None else None,
            "restarts": restarts,
        }
        ablation_curves[label] = gap

    ar_ref = res_ill["metrics"]["AR-FISTA"]["iters_to_1e-6"]
    plot_sensitivity_and_ablation(
        lam_ratios, lam_iters, rho_vals, rho_iters, ar_ref, ablation_curves,
        os.path.join(out_dir, "fig3_sensitivity_ablation.pdf")
    )

    A_cs, b_cs, x_cs, _, _, lmax_cs = generate_lasso_data(140, 256, 16, rho_corr=0.65, noise_std=0.05, seed=7)
    lam_cs = 0.04 * lmax_cs
    K_cs = 50
    recoveries = {}
    mses_cs = {}
    for m_name, fn in [
        ("SubGD", lambda: subgradient_lasso(A_cs, b_cs, lam_cs, max_iter=K_cs)),
        ("ISTA", lambda: ista_lasso(A_cs, b_cs, lam_cs, max_iter=K_cs)),
        ("FISTA", lambda: fista_lasso(A_cs, b_cs, lam_cs, max_iter=K_cs)),
        ("ADMM", lambda: admm_lasso(A_cs, b_cs, lam_cs, rho=1.0, max_iter=K_cs)),
        ("AR-FISTA", lambda: ar_fista_lasso(A_cs, b_cs, lam_cs, max_iter=K_cs)),
    ]:
        x_hat = fn()[0]
        recoveries[m_name] = x_hat
        mses_cs[m_name] = float(np.mean((x_hat - x_cs) ** 2))
    plot_signal_recovery(x_cs, recoveries, mses_cs, os.path.join(out_dir, "fig4_signal_recovery.pdf"))

    summary = {
        "lasso_well": res_well,
        "lasso_ill": res_ill,
        "lasso_large": res_large,
        "logistic": {"n": 1500, "d": 400, "lam": round(lam_lg, 5), "f_star": round(f_lg_star, 6), "metrics": res_log},
        "scaling": {"dims": dims, "times_ms": scaling_times},
        "lambda_sensitivity": {"ratios": lam_ratios, "iters": lam_iters},
        "admm_rho_sensitivity": {"rhos": rho_vals, "iters": rho_iters, "ar_fista_ref": ar_ref},
        "ablation": ablation_summary,
        "signal_recovery_mse": {k: round(v, 6) for k, v in mses_cs.items()},
    }
    with open(os.path.join(out_dir, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
