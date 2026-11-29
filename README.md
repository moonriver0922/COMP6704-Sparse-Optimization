# COMP 6704 Individual Assignment

Code for my COMP 6704 (Advanced Topics in Optimization, PolyU Fall 2026) individual assignment comparing six solvers (SubGD, ISTA, FISTA, CCD, ADMM, and AR-FISTA) on LASSO, L1-regularized logistic regression, dimensionality scaling, parameter sensitivity, and 1D sparse signal recovery.

## Structure

- `run_experiments.py`: main entry point to run all benchmarks and export figures/metrics.
- `src/datasets.py`: synthetic generators for LASSO, logistic regression, and compressed sensing.
- `src/objectives.py`: loss functions, gradients, proximal soft-thresholding, Lipschitz bounds, and metrics.
- `src/solvers/lasso.py`: SubGD, ISTA, FISTA, CCD, ADMM, and AR-FISTA for LASSO.
- `src/solvers/logistic.py`: SubGD, ISTA, FISTA, and AR-FISTA for L1-regularized logistic regression.
- `src/plotting.py`: figure generation utilities.
- `requirements.txt`: Python dependencies.

## Usage

Install dependencies (Python 3.9+):

```bash
pip install -r requirements.txt
```

Run all benchmarks:

```bash
python3 run_experiments.py
```

The script uses fixed random seeds and finishes in under a minute on a standard CPU. Output figures are saved to `figures/` and numerical metrics to `results/results_summary.json`.
