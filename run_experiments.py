"""Main driver script for COMP 6704 sparse optimization benchmarks."""

import json
import os
import numpy as np

from src.datasets import generate_lasso_data, generate_logistic_data
from src.objectives import (
    compute_lipschitz_lasso,
    compute_lipschitz_logistic,
    iters_to_tol,
    support_f1,
)
from src.solvers import (
    subgradient_lasso,
    ista_lasso,
    fista_lasso,
    ccd_lasso,
    admm_lasso,
    ar_fista_lasso,
    subgradient_logistic,
    ista_logistic,
    fista_logistic,
    ar_fista_logistic,
)
from src.plotting import (
    plot_lasso_convergence,
    plot_logistic_and_scaling,
    plot_sensitivity_and_ablation,
    plot_signal_recovery,
)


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


def main():
    root_dir = os.path.dirname(os.path.abspath(__file__))
    fig_dir = os.path.join(root_dir, "figures")
    res_dir = os.path.join(root_dir, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # 1. LASSO across three conditioning and scale regimes
    A_w, b_w, x_w, At_w, bt_w, lmax_w = generate_lasso_data(600, 200, 25, rho_corr=0.0, noise_std=0.15, seed=42)
    res_well, _ = run_lasso_benchmark("Well-Conditioned", A_w, b_w, x_w, At_w, bt_w, 0.08 * lmax_w, max_iter=500)

    A_i, b_i, x_i, At_i, bt_i, lmax_i = generate_lasso_data(600, 500, 30, rho_corr=0.85, noise_std=0.15, seed=101)
    lam_i = 0.05 * lmax_i
    res_ill, curves_ill = run_lasso_benchmark("Ill-Conditioned", A_i, b_i, x_i, At_i, bt_i, lam_i, max_iter=800)

    A_l, b_l, x_l, At_l, bt_l, lmax_l = generate_lasso_data(2000, 1000, 50, rho_corr=0.80, noise_std=0.15, seed=303)
    res_large, curves_large = run_lasso_benchmark(
        "Large-Scale", A_l, b_l, x_l, At_l, bt_l, 0.05 * lmax_l, max_iter=500, include_ccd=False
    )
    plot_lasso_convergence(curves_ill, curves_large, os.path.join(fig_dir, "fig1_lasso_convergence.pdf"))

    # 2. L1-Regularized Logistic Regression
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

    # 3. Dimensionality scaling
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
    plot_logistic_and_scaling(curves_log, dims, scaling_times, os.path.join(fig_dir, "fig2_logistic_and_scaling.pdf"))

    # 4. Sensitivity and restart ablation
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
        os.path.join(fig_dir, "fig3_sensitivity_ablation.pdf")
    )

    # 5. Finite-budget 1D compressed sensing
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
    plot_signal_recovery(x_cs, recoveries, mses_cs, os.path.join(fig_dir, "fig4_signal_recovery.pdf"))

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
    out_json = os.path.join(res_dir, "results_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved metrics to", out_json)


if __name__ == "__main__":
    main()
