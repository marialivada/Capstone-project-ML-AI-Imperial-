"""
BBO capstone - weekly query helper
==================================

For each of the eight functions this script:
  1. loads your data (the initial .npy files plus any points you have added since),
  2. summarises what the data says (best point so far, whether the top outputs
     are clustered or scattered, how much of the space is still empty),
  3. fits a Gaussian-process surrogate model,
  4. proposes three candidate queries:
       - EXPLOIT : where the model predicts the highest output (near the best region)
       - BALANCED: highest Expected Improvement (trades off high prediction and uncertainty)
       - EXPLORE : where the model is most uncertain
  5. prints each candidate in portal format (0.xxxxxx-0.xxxxxx-...).

The script does NOT decide for you. Read the summary, look at the three options,
and pick the one that matches what you want to learn from that function this week.

Usage
-----
    python bbo_week.py --data path/to/initial_data

Expected folder layout (as supplied by the course):
    initial_data/function_1/initial_inputs.npy
    initial_data/function_1/initial_outputs.npy
    ...
    initial_data/function_8/...

Adding weekly results
---------------------
Create a CSV file (default name: new_points.csv, in the same folder you pass with
--data) with one row per returned result, for example:

    function,query,output
    1,0.123456-0.654321,0.0012
    2,0.500000-0.500000,0.3141

The script appends these to the initial data automatically.
"""

import argparse
import csv
import os
import warnings

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

warnings.filterwarnings("ignore")  # sklearn GP convergence warnings are noisy with 10 points

UPPER = 0.999999  # portal values must start with "0."
SEED = 42


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_function(data_dir, k):
    folder = os.path.join(data_dir, f"function_{k}")
    X = np.load(os.path.join(folder, "initial_inputs.npy"))
    y = np.load(os.path.join(folder, "initial_outputs.npy")).ravel()
    return X, y


def load_new_points(csv_path):
    """Return {function_number: (list_of_x, list_of_y)} from the weekly CSV."""
    extra = {}
    if not os.path.exists(csv_path):
        return extra
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            k = int(row["function"])
            x = [float(v) for v in row["query"].strip().split("-")]
            y = float(row["output"])
            extra.setdefault(k, ([], []))
            extra[k][0].append(x)
            extra[k][1].append(y)
    return extra


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def fmt(x):
    """Portal format: each value 0.xxxxxx, joined by hyphens."""
    x = np.clip(x, 0.0, UPPER)
    return "-".join(f"{v:.6f}" for v in x)


def pairwise_mean(A):
    if len(A) < 2:
        return 0.0
    d = np.linalg.norm(A[:, None, :] - A[None, :, :], axis=-1)
    return d[np.triu_indices(len(A), 1)].mean()


def nearest_dist(c, X):
    return np.linalg.norm(X - c, axis=1).min()


def expected_improvement(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-12)
    z = (mu - best - xi) / sd
    return (mu - best - xi) * norm.cdf(z) + sd * norm.pdf(z)


# ----------------------------------------------------------------------------
# Per-function analysis
# ----------------------------------------------------------------------------
def analyse(k, X, y, rng, n_random=20000, n_local=5000, local_sigma=0.05):
    n, d = X.shape
    order = np.argsort(y)[::-1]
    best_x, best_y = X[order[0]], y[order[0]]

    # --- Is the good region clustered or scattered? -----------------------
    top = X[order[: min(3, n)]]
    spread_top = pairwise_mean(top)
    spread_all = pairwise_mean(X)
    ratio = spread_top / spread_all if spread_all > 0 else np.nan
    if ratio < 0.6:
        pattern = "CLUSTERED - top outputs sit close together (leans towards exploiting)"
    elif ratio > 0.9:
        pattern = "SCATTERED - top outputs are far apart (leans towards exploring)"
    else:
        pattern = "MIXED - no clear pattern yet"

    y_range = y.max() - y.min()
    flat = y_range < 1e-6 * max(1.0, abs(y).max())

    # --- Fit GP surrogate on standardised outputs -------------------------
    y_mean, y_std = y.mean(), y.std() if y.std() > 0 else 1.0
    y_s = (y - y_mean) / y_std
    kernel = (
        ConstantKernel(1.0, (1e-3, 1e3))
        * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 1e1), nu=2.5)
        + WhiteKernel(1e-3, (1e-8, 1e0))
    )
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=False,
                                  n_restarts_optimizer=10, random_state=SEED)
    gp.fit(X, y_s)

    # --- Candidate points: global random + local around best --------------
    cand_global = rng.uniform(0, UPPER, size=(n_random, d))
    cand_local = np.clip(best_x + rng.normal(0, local_sigma, size=(n_local, d)), 0, UPPER)
    cand = np.vstack([cand_global, cand_local])

    mu, sd = gp.predict(cand, return_std=True)
    ei = expected_improvement(mu, sd, y_s.max())

    picks = {
        "EXPLOIT ": cand[np.argmax(mu)],
        "BALANCED": cand[np.argmax(ei)],
        "EXPLORE ": cand[np.argmax(sd)],
    }

    # --- Report -----------------------------------------------------------
    print("=" * 78)
    print(f"FUNCTION {k}   |   {d}D   |   {n} data points")
    print("-" * 78)
    print(f"Best output so far : {best_y:.6g}")
    print(f"  at               : {fmt(best_x)}")
    print(f"Output range       : {y.min():.4g}  to  {y.max():.4g}")
    if flat:
        print("  WARNING: outputs are almost constant - the model has very little to learn from.")
    print(f"Top-3 pattern      : {pattern}  (ratio {ratio:.2f})")
    print(f"Fitted kernel      : {gp.kernel_}")
    print()
    print(f"{'Option':9} {'pred. output':>13} {'uncertainty':>12} {'dist. to nearest':>17}   query")
    for name, x in picks.items():
        m, s = gp.predict(x[None, :], return_std=True)
        m_real = m[0] * y_std + y_mean
        s_real = s[0] * y_std
        print(f"{name:9} {m_real:13.4g} {s_real:12.4g} {nearest_dist(x, X):17.3f}   {fmt(x)}")
    print()
    return picks


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing function_1 ... function_8")
    ap.add_argument("--new", default=None, help="CSV of weekly results (default: <data>/new_points.csv)")
    args = ap.parse_args()

    rng = np.random.default_rng(SEED)
    extra = load_new_points(args.new or os.path.join(args.data, "new_points.csv"))

    for k in range(1, 9):
        X, y = load_function(args.data, k)
        if k in extra:
            X = np.vstack([X, np.array(extra[k][0])])
            y = np.concatenate([y, np.array(extra[k][1])])
        analyse(k, X, y, rng)


if __name__ == "__main__":
    main()
