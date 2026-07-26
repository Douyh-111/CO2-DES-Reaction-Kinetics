#!/usr/bin/env python3
"""
Fructose Dehydration to HMF - Kinetic Parameter Fitting
=======================================================

This script fits time-dependent fructose conversion and HMF yield data to
a kinetic model describing parallel reaction pathways in a CO2/DES
(deep eutectic solvent) system.

Reaction Network
----------------
    Fructose (A) --k1--> HMF (B)          [first-order in A]
    Fructose (A) --k2--> Humins (C)       [nth-order in A, n = 1 or 2]
    HMF      (B) --k3--> Humins (C)       [mth-order in B, m = 1 or 2]

Four reaction-order combinations can be tested:
    1. both first-order  (n=1, m=1)
    2. both second-order (n=2, m=2)
    3. fructose-to-humins first, HMF-to-humins second (n=1, m=2)
    4. fructose-to-humins second, HMF-to-humins first (n=2, m=1)

The ODE system is solved numerically using scipy.integrate.odeint, and
parameters (k1, k2, k3) are estimated by minimizing the sum of squared
residuals with scipy.optimize.minimize (L-BFGS-B).

Usage
-----
    python fructose_dehydration_kinetics.py
    python fructose_dehydration_kinetics.py --data my_data.csv
    python fructose_dehydration_kinetics.py --order-fru 2 --order-hmf 2
    python fructose_dehydration_kinetics.py --data my_data.csv --output-dir results/

Data Format
-----------
Input CSV must have three columns:
    time_min, fructose_conversion_pct, hmf_yield_pct

Example:
    time_min,fructose_conversion_pct,hmf_yield_pct
    0,0.00,0.00
    1,5.04,1.91
    5,20.99,9.15
    ...

Output
------
    - Fitted parameters (k1, k2, k3) with 95% confidence intervals
    - R^2 for fructose conversion and HMF yield
    - Maximum HMF yield (experimental vs. theoretical)
    - kinetics_fit_results.csv: per-timepoint experimental and fitted values
    - kinetics_parameters_summary.txt: full summary
    - Plot windows (interactive)

Reference
---------
Dou, Y.; Oshima, Y.; Akizuki, M.
Effect of CO2 Addition on Extraction and Solid Acid Catalysis in
Choline Chloride Based Deep Eutectic Solvents. Doctoral Thesis, 2026.
"""

import argparse
import os
import sys
import time as time_module

import numpy as np
import numpy.linalg as la
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import minimize
from scipy.stats import t as t_dist
import pandas as pd


# ---------------------------------------------------------------------------
# Default example data (from thesis, ChCl:Gly, 60 degC, 10 MPa, CO2/DES)
# ---------------------------------------------------------------------------

DEFAULT_T = np.array([0, 1, 5, 15, 30, 45, 60, 90, 120])
DEFAULT_CONV = np.array([0.00, 5.04, 20.99, 54.01, 71.66, 81.90, 88.09, 91.95, 94.95])
DEFAULT_YIELD = np.array([0.00, 1.91, 9.15, 27.08, 34.54, 35.54, 35.98, 34.06, 30.86])


# ---------------------------------------------------------------------------
# Kinetic model builder
# ---------------------------------------------------------------------------

def build_ode_system(order_fru_humins, order_hmf_humins):
    """Build the ODE system for given reaction orders.

    Parameters
    ----------
    order_fru_humins : int (1 or 2)
        Reaction order for fructose-to-humins pathway.
    order_hmf_humins : int (1 or 2)
        Reaction order for HMF-to-humins pathway.

    Returns
    -------
    model : callable
        Function with signature model(y, t, k1, k2, k3).
    full_model : callable
        Extended model that also tracks humins (C).
    """

    def model(y, t, k1, k2, k3):
        A, B = y
        dAdt = -k1 * A - k2 * A ** order_fru_humins
        dBdt = k1 * A - k3 * B ** order_hmf_humins
        return [dAdt, dBdt]

    def full_model(y, t, k1, k2, k3):
        A, B, C = y
        dAdt = -k1 * A - k2 * A ** order_fru_humins
        dBdt = k1 * A - k3 * B ** order_hmf_humins
        dCdt = k2 * A ** order_fru_humins + k3 * B ** order_hmf_humins
        return [dAdt, dBdt, dCdt]

    return model, full_model


# ---------------------------------------------------------------------------
# Objective and metrics
# ---------------------------------------------------------------------------

def make_objective(model_func, t_data, A_data, B_data):
    """Create the objective function for parameter optimization."""

    def objective(params):
        k1, k2, k3 = params
        sol = odeint(model_func, [100, 0], t_data, args=(k1, k2, k3))
        A_pred = sol[:, 0]
        B_pred = sol[:, 1]
        res_A = A_data - A_pred
        res_B = B_data - B_pred
        return np.sum(res_A ** 2) + np.sum(res_B ** 2)

    return objective


def calculate_r2(y_true, y_pred):
    """Calculate coefficient of determination R^2."""
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / (ss_tot + 1e-10)
    return max(0.0, min(1.0, r2))


def calculate_parameter_uncertainty(objective_func, params, residuals, alpha=0.05):
    """Estimate parameter uncertainty via numerical Hessian.

    Parameters
    ----------
    objective_func : callable
        The objective function being minimized.
    params : np.ndarray
        Optimized parameter values.
    residuals : np.ndarray
        Residuals at the optimum.
    alpha : float
        Significance level for confidence intervals (default 0.05 = 95% CI).

    Returns
    -------
    std_dev : np.ndarray
        Standard deviations of each parameter.
    conf_intervals : np.ndarray
        Half-width of the confidence interval for each parameter.
    """
    n = len(residuals)
    p = len(params)
    dof = max(1, n - p)
    rss = np.sum(residuals ** 2)

    hessian = np.zeros((p, p))
    epsilon = 1e-4 * np.maximum(np.abs(params), 1e-6)
    f0 = objective_func(params)

    for i in range(p):
        params_plus = params.copy()
        params_plus[i] += epsilon[i]
        f_plus = objective_func(params_plus)

        params_minus = params.copy()
        params_minus[i] -= epsilon[i]
        f_minus = objective_func(params_minus)

        hessian[i, i] = (f_plus - 2 * f0 + f_minus) / (epsilon[i] ** 2)

    min_eigenvalue = np.min(np.linalg.eigvals(hessian))
    if min_eigenvalue <= 1e-10:
        reg_factor = max(1e-6, -min_eigenvalue + 1e-6)
        hessian += np.eye(p) * reg_factor
        print(f"  Warning: Hessian regularization applied "
              f"(lambda_min = {min_eigenvalue:.2e})")

    try:
        cov_matrix = np.linalg.inv(hessian) * rss / dof
    except np.linalg.LinAlgError:
        print("  Warning: singular Hessian, using pseudo-inverse")
        cov_matrix = np.linalg.pinv(hessian) * rss / dof

    diag_cov = np.diag(cov_matrix)
    if np.any(diag_cov < 0):
        diag_cov = np.abs(diag_cov) + 1e-10
        np.fill_diagonal(cov_matrix, diag_cov)

    std_dev = np.sqrt(np.maximum(np.diag(cov_matrix), 1e-10))

    try:
        t_value = t_dist.ppf(1 - alpha / 2, dof)
    except Exception:
        t_value = 1.96

    conf_intervals = t_value * std_dev
    return std_dev, conf_intervals


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

def optimize_parameters(objective_func, max_attempts=200, min_r2=0.8,
                        model_func=None, t_data=None, A_data=None, B_data=None):
    """Run multi-start optimization to find the best parameter set.

    Parameters
    ----------
    objective_func : callable
    max_attempts : int
        Maximum number of random restarts.
    min_r2 : float
        Minimum acceptable average R^2.
    model_func : callable
        The ODE model (needed for R^2 evaluation).
    t_data, A_data, B_data : np.ndarray
        Experimental data (needed for R^2 evaluation).

    Returns
    -------
    dict with keys: params, r2_A, r2_B, avg_r2, A_pred, B_pred, residuals,
                    attempts, result
    """
    best = {
        "params": None,
        "r2_A": 0, "r2_B": 0, "avg_r2": 0,
        "A_pred": None, "B_pred": None,
        "residuals": None, "attempts": 0, "result": None,
    }

    bounds = [(1e-6, 1), (1e-6, 1), (1e-6, 1)]
    start_time = time_module.time()

    for attempt in range(1, max_attempts + 1):
        initial_guess = np.random.uniform(0.0001, 0.1, 3)
        result = minimize(objective_func, initial_guess,
                          bounds=bounds, method="L-BFGS-B")

        if not result.success:
            continue

        k1, k2, k3 = result.x
        sol = odeint(model_func, [100, 0], t_data, args=(k1, k2, k3))
        A_pred = sol[:, 0]
        B_pred = sol[:, 1]
        r2_A = calculate_r2(A_data, A_pred)
        r2_B = calculate_r2(B_data, B_pred)
        avg_r2 = (r2_A + r2_B) / 2

        if avg_r2 > best["avg_r2"]:
            best.update({
                "params": result.x,
                "r2_A": r2_A, "r2_B": r2_B, "avg_r2": avg_r2,
                "A_pred": A_pred, "B_pred": B_pred,
                "residuals": np.concatenate([A_data - A_pred, B_data - B_pred]),
                "attempts": attempt, "result": result,
            })
            print(f"  Attempt #{attempt}: avg R^2 = {avg_r2:.6f}")

        if avg_r2 > 0.95:
            break

    elapsed = time_module.time() - start_time
    best["elapsed"] = elapsed
    print(f"  Optimization completed in {elapsed:.1f}s "
          f"({best['attempts']} attempts evaluated)")

    return best


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(filepath):
    """Load experimental data from CSV.

    Parameters
    ----------
    filepath : str
        Path to CSV with columns: time_min, fructose_conversion_pct, hmf_yield_pct

    Returns
    -------
    t_data : np.ndarray
    A_data : np.ndarray  (fructose remaining, 100 - conversion)
    B_data : np.ndarray  (HMF yield)
    """
    df = pd.read_csv(filepath)
    t_data = df["time_min"].values.astype(float)
    conversion = df["fructose_conversion_pct"].values.astype(float)
    hmf_yield = df["hmf_yield_pct"].values.astype(float)
    A_data = 100.0 - conversion
    B_data = hmf_yield
    return t_data, A_data, B_data


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(t_data, A_data, B_data, params, model_func, full_model_func,
                 r2_A, r2_B, order_label):
    """Generate fitting result plots."""
    k1, k2, k3 = params

    t_smooth = np.linspace(0, max(t_data), 1000)
    sol_smooth = odeint(model_func, [100, 0], t_smooth, args=(k1, k2, k3))
    A_smooth = sol_smooth[:, 0]
    B_smooth = sol_smooth[:, 1]

    max_B_idx = np.argmax(B_smooth)
    max_B_time = t_smooth[max_B_idx]
    max_B_value = B_smooth[max_B_idx]
    max_B_exp = np.max(B_data)
    max_B_exp_time = t_data[np.argmax(B_data)]

    sol_full = odeint(full_model_func, [100, 0, 0], t_smooth, args=(k1, k2, k3))
    C_smooth = sol_full[:, 2]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Top-left: Fructose
    axes[0, 0].plot(t_data, A_data, "bo", markersize=8, label="Experimental")
    axes[0, 0].plot(t_smooth, A_smooth, "r-", linewidth=2,
                    label=f"Fitted (R^2={r2_A:.4f})")
    axes[0, 0].set_xlabel("Time (min)")
    axes[0, 0].set_ylabel("Fructose remaining (%)")
    axes[0, 0].set_title(f"Fructose concentration ({order_label})")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.5)

    # Top-right: HMF
    axes[0, 1].plot(t_data, B_data, "go", markersize=8, label="Experimental")
    axes[0, 1].plot(t_smooth, B_smooth, "m-", linewidth=2,
                    label=f"Fitted (R^2={r2_B:.4f})")
    axes[0, 1].plot(max_B_time, max_B_value, "r*", markersize=12,
                    label=f"Max ({max_B_value:.2f}%, {max_B_time:.1f} min)")
    axes[0, 1].set_xlabel("Time (min)")
    axes[0, 1].set_ylabel("HMF yield (%)")
    axes[0, 1].set_title(f"HMF concentration ({order_label})")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.5)

    # Bottom-left: combined
    axes[1, 0].plot(t_smooth, A_smooth, "r-", linewidth=2, label="Fructose (fit)")
    axes[1, 0].plot(t_smooth, B_smooth, "m-", linewidth=2, label="HMF (fit)")
    axes[1, 0].plot(t_data, A_data, "bo", markersize=8, label="Fructose (exp)")
    axes[1, 0].plot(t_data, B_data, "go", markersize=8, label="HMF (exp)")
    axes[1, 0].plot(max_B_time, max_B_value, "r*", markersize=12,
                    label=f"Max HMF ({max_B_value:.2f}%)")
    axes[1, 0].set_xlabel("Time (min)")
    axes[1, 0].set_ylabel("Concentration (%)")
    axes[1, 0].set_title(f"Combined kinetic curves ({order_label})")
    axes[1, 0].legend(loc="best")
    axes[1, 0].grid(True, alpha=0.5)

    # Bottom-right: Humins
    axes[1, 1].plot(t_smooth, C_smooth, "b-", linewidth=2, label="Humins (predicted)")
    axes[1, 1].set_xlabel("Time (min)")
    axes[1, 1].set_ylabel("Humins concentration (%)")
    axes[1, 1].set_title("Humins formation (predicted)")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.5)

    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Output saving
# ---------------------------------------------------------------------------

def save_results(output_dir, params, std_dev, conf_intervals,
                 r2_A, r2_B, avg_r2, t_data, A_data, B_data,
                 A_pred, B_pred, C_pred, final_C,
                 max_B_exp, max_B_exp_time, max_B_value, max_B_time,
                 attempts, elapsed, order_label):
    """Save fitting results to CSV and TXT files."""
    k1, k2, k3 = params
    k1_std, k2_std, k3_std = std_dev
    k1_ci, k2_ci, k3_ci = conf_intervals

    # CSV
    rows = []
    for i in range(len(t_data)):
        rows.append({
            "time_min": t_data[i],
            "fructose_exp_pct": 100 - A_data[i],
            "fructose_fit_pct": 100 - A_pred[i],
            "hmf_exp_pct": B_data[i],
            "hmf_fit_pct": B_pred[i],
            "humins_pred_pct": C_pred[i],
        })
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, "kinetics_fit_results.csv"), index=False)

    # Summary TXT
    with open(os.path.join(output_dir, "kinetics_parameters_summary.txt"), "w") as f:
        f.write(f"Kinetic Fitting Results - {order_label}\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"Date: {time_module.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Elapsed time: {elapsed:.1f} s\n")
        f.write(f"Optimization attempts: {attempts}\n\n")
        f.write("Optimized parameters (95% CI):\n")
        f.write(f"  k1 = {k1:.6f} +/- {k1_ci:.6f} min^-1  (std: {k1_std:.6f})\n")
        f.write(f"  k2 = {k2:.6f} +/- {k2_ci:.6f} min^-1  (std: {k2_std:.6f})\n")
        f.write(f"  k3 = {k3:.6f} +/- {k3_ci:.6f} min^-1  (std: {k3_std:.6f})\n\n")
        f.write("Goodness of fit:\n")
        f.write(f"  R^2 for fructose = {r2_A:.6f}\n")
        f.write(f"  R^2 for HMF      = {r2_B:.6f}\n")
        f.write(f"  Average R^2      = {avg_r2:.6f}\n\n")
        f.write("Maximum HMF yield:\n")
        f.write(f"  Experimental: time = {max_B_exp_time} min, "
                f"value = {max_B_exp:.2f}%\n")
        f.write(f"  Theoretical:  time = {max_B_time:.2f} min, "
                f"value = {max_B_value:.2f}%\n\n")
        f.write(f"Theoretical final humins: {final_C:.2f}%\n")

    print(f"\nResults saved to '{output_dir}/'")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fit fructose dehydration to HMF kinetics "
                    "in a CO2/DES system.")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to CSV file. Columns: time_min, "
                             "fructose_conversion_pct, hmf_yield_pct. "
                             "If not provided, built-in example data is used.")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="Directory for output files (default: current dir).")
    parser.add_argument("--order-fru", type=int, choices=[1, 2], default=2,
                        help="Reaction order for fructose-to-humins "
                             "(default: 2).")
    parser.add_argument("--order-hmf", type=int, choices=[1, 2], default=2,
                        help="Reaction order for HMF-to-humins "
                             "(default: 2).")
    parser.add_argument("--max-attempts", type=int, default=200,
                        help="Maximum optimization attempts (default: 200).")
    parser.add_argument("--min-r2", type=float, default=0.8,
                        help="Minimum acceptable average R^2 (default: 0.8).")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip interactive plot windows.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    if args.data:
        print(f"Loading data from: {args.data}")
        t_data, A_data, B_data = load_data(args.data)
    else:
        print("Using built-in example data (ChCl:Gly, 60 degC, 10 MPa).")
        t_data, A_data, B_data = DEFAULT_T, 100 - DEFAULT_CONV, DEFAULT_YIELD

    order_label = (f"fructose-to-humins: {args.order_fru}st/nd-order, "
                   f"HMF-to-humins: {args.order_hmf}st/nd-order")
    print(f"Reaction order assumption: {order_label}\n")

    # Build model
    model_func, full_model_func = build_ode_system(
        args.order_fru, args.order_hmf)
    objective_func = make_objective(model_func, t_data, A_data, B_data)

    # Optimize
    print("Starting optimization...")
    best = optimize_parameters(
        objective_func,
        max_attempts=args.max_attempts,
        min_r2=args.min_r2,
        model_func=model_func,
        t_data=t_data, A_data=A_data, B_data=B_data,
    )

    if best["params"] is None:
        print("No acceptable fit found.", file=sys.stderr)
        sys.exit(1)

    k1, k2, k3 = best["params"]

    # Parameter uncertainty
    std_dev, conf_intervals = calculate_parameter_uncertainty(
        objective_func, best["params"], best["residuals"])

    # Smooth curves
    t_smooth = np.linspace(0, max(t_data), 1000)
    sol_smooth = odeint(model_func, [100, 0], t_smooth, args=(k1, k2, k3))
    max_B_idx = np.argmax(sol_smooth[:, 1])
    max_B_time = t_smooth[max_B_idx]
    max_B_value = sol_smooth[max_B_idx, 1]
    max_B_exp = np.max(B_data)
    max_B_exp_time = t_data[np.argmax(B_data)]

    # Humins
    sol_full = odeint(full_model_func, [100, 0, 0], t_smooth, args=(k1, k2, k3))
    C_pred = []
    for t_val in t_data:
        sol_t = odeint(full_model_func, [100, 0, 0], [0, t_val],
                       args=(k1, k2, k3))
        C_pred.append(sol_t[-1, 2])
    C_pred = np.array(C_pred)
    final_C = sol_full[-1, 2]

    # Print results
    k1_ci, k2_ci, k3_ci = conf_intervals
    k1_std, k2_std, k3_std = std_dev
    print("\n" + "=" * 55)
    print("  Final Fitting Results")
    print("=" * 55)
    print(f"  k1 = {k1:.6f} +/- {k1_ci:.6f} min^-1  (std: {k1_std:.6f})")
    print(f"  k2 = {k2:.6f} +/- {k2_ci:.6f} min^-1  (std: {k2_std:.6f})")
    print(f"  k3 = {k3:.6f} +/- {k3_ci:.6f} min^-1  (std: {k3_std:.6f})")
    print(f"  R^2 for fructose = {best['r2_A']:.6f}")
    print(f"  R^2 for HMF      = {best['r2_B']:.6f}")
    print(f"  Average R^2      = {best['avg_r2']:.6f}")
    print(f"  Max HMF (exp):     {max_B_exp_time} min, {max_B_exp:.2f}%")
    print(f"  Max HMF (theory):  {max_B_time:.2f} min, {max_B_value:.2f}%")
    print(f"  Final humins:      {final_C:.2f}%")
    print("=" * 55)

    # Plot
    if not args.no_plot:
        plot_results(t_data, A_data, B_data, best["params"],
                     model_func, full_model_func,
                     best["r2_A"], best["r2_B"], order_label)

    # Save
    save_results(
        args.output_dir, best["params"], std_dev, conf_intervals,
        best["r2_A"], best["r2_B"], best["avg_r2"],
        t_data, A_data, B_data, best["A_pred"], best["B_pred"],
        C_pred, final_C,
        max_B_exp, max_B_exp_time, max_B_value, max_B_time,
        best["attempts"], best["elapsed"], order_label,
    )


if __name__ == "__main__":
    main()
