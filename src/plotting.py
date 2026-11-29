"""Plotting utilities for all report figures."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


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
