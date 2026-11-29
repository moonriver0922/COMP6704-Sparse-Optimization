# COMP 6704 Individual Assignment

This repository contains the experiment code for my COMP 6704 (Advanced Topics in Optimization, PolyU Fall 2026) individual assignment. It implements and compares six solvers (SubGD, ISTA, FISTA, CCD, ADMM, and AR-FISTA) on LASSO, L1-regularized logistic regression, dimensionality scaling, parameter sensitivity, and 1D sparse signal recovery.

## Requirements

- Python 3.9+
- `numpy`, `scipy`, `matplotlib`

Install the required packages with:

```bash
pip install numpy scipy matplotlib
```

## Usage

Run the experiment script directly:

```bash
python3 run_experiments.py
```

The script uses fixed random seeds and takes about 40–60 seconds on a standard CPU. After running, it writes all numerical metrics to `results_summary.json` and saves the four figures (`fig1_lasso_convergence.pdf`, `fig2_logistic_and_scaling.pdf`, `fig3_sensitivity_ablation.pdf`, `fig4_signal_recovery.pdf`) in the current directory.
