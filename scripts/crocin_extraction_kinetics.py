#!/usr/bin/env python3
"""
Crocin I Extraction Kinetics Fitting (Washing-Diffusion Model)
==============================================================

This script fits time-dependent extraction yield data using a biexponential
washing-diffusion kinetic model commonly applied to solid-liquid extraction
of bioactive compounds from plant materials.

Model
-----
The extraction process is divided into two stages:

    c(t) = cw * (1 - exp(-kw * t)) + cd * (1 - exp(-kd * t))

where:
    cw  = extractable yield of the fast-desorbing (washing) fraction (mg/g)
    kw  = rate constant of the washing stage (1/min)
    cd  = extractable yield of the slow-desorbing (diffusion) fraction (mg/g)
    kd  = rate constant of the diffusion stage (1/min)

The total asymptotic yield is cw + cd.

Usage
-----
    python crocin_extraction_kinetics.py
    python crocin_extraction_kinetics.py --data my_data.csv
    python crocin_extraction_kinetics.py --data my_data.csv --output-dir results/

Data Format
-----------
Input CSV must have two columns:
    time_min, crocin_yield_mg_per_g

Example:
    time_min,crocin_yield_mg_per_g
    1,81.90
    5,126.82
    15,137.74
    ...

Output
------
    - Fitted parameters printed to console (with standard deviations and R^2)
    - fitted_parameters.csv: optimized parameter values
    - predicted_yield.csv: minute-by-minute yield predictions (0-180 min)
    - Plot window (interactive) showing data, fit, and prediction

Reference
---------
Dou, Y.; Oshima, Y.; Akizuki, M.
Effect of CO2 Addition on Extraction and Solid Acid Catalysis in
Choline Chloride Based Deep Eutectic Solvents. Doctoral Thesis, 2026.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Model definition
# ---------------------------------------------------------------------------

def extraction_model(t, cw, kw, cd, kd):
    """
    Biexponential washing-diffusion extraction kinetics model.

    Parameters
    ----------
    t  : float or array
        Extraction time (min).
    cw : float
        Extractable yield of the washing fraction (mg/g).
    kw : float
        Rate constant of the washing stage (1/min).
    cd : float
        Extractable yield of the diffusion fraction (mg/g).
    kd : float
        Rate constant of the diffusion stage (1/min).

    Returns
    -------
    float or array
        Cumulative extraction yield at time t (mg/g).
    """
    return cw * (1 - np.exp(-kw * t)) + cd * (1 - np.exp(-kd * t))


# ---------------------------------------------------------------------------
# Default example data (from thesis, CO2/DES system, 40 deg C, 10 MPa)
# ---------------------------------------------------------------------------

DEFAULT_T = np.array([1, 5, 15, 30, 45, 60, 90, 120])
DEFAULT_C = np.array([81.90, 126.82, 137.74, 145.72, 145.37, 146.50, 148.92, 150.17])


# ---------------------------------------------------------------------------
# Main routine
# ---------------------------------------------------------------------------

def load_data(filepath):
    """Load experimental data from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to CSV with columns ``time_min`` and ``crocin_yield_mg_per_g``.

    Returns
    -------
    t : np.ndarray
        Time points (min).
    c : np.ndarray
        Extraction yields (mg/g).
    """
    df = pd.read_csv(filepath)
    t = df["time_min"].values.astype(float)
    c = df["crocin_yield_mg_per_g"].values.astype(float)
    return t, c


def fit_model(t_exp, c_exp):
    """Fit the biexponential model to experimental data.

    Parameters
    ----------
    t_exp : np.ndarray
        Experimental time points.
    c_exp : np.ndarray
        Experimental yields.

    Returns
    -------
    params : tuple of float
        (cw, kw, cd, kd) optimized values.
    cov    : np.ndarray
        Covariance matrix.
    r2     : float
        Coefficient of determination.
    """
    p0 = [100, 0.5, 50, 0.02]
    bounds = ([0, 0, 0, 0], [np.inf, np.inf, np.inf, np.inf])

    params, cov = curve_fit(extraction_model, t_exp, c_exp,
                            p0=p0, bounds=bounds, maxfev=5000)

    c_pred = extraction_model(t_exp, *params)
    ss_res = np.sum((c_exp - c_pred) ** 2)
    ss_tot = np.sum((c_exp - np.mean(c_exp)) ** 2)
    r2 = 1 - ss_res / ss_tot

    return params, cov, r2


def print_results(params, cov, r2):
    """Print fitting results to console."""
    cw, kw, cd, kd = params
    perr = np.sqrt(np.diag(cov))

    print("=" * 55)
    print("  Washing-Diffusion Model Fitting Results")
    print("=" * 55)
    print(f"  cw (washing yield)      = {cw:.2f} +/- {perr[0]:.2f} mg/g")
    print(f"  kw (washing rate)       = {kw:.6f} +/- {perr[1]:.6f} 1/min")
    print(f"  cd (diffusion yield)    = {cd:.2f} +/- {perr[2]:.2f} mg/g")
    print(f"  kd (diffusion rate)     = {kd:.6f} +/- {perr[3]:.6f} 1/min")
    print(f"  Total asymptotic yield  = {cw + cd:.2f} mg/g")
    print(f"  R^2                     = {r2:.6f}")
    print("=" * 55)


def plot_results(t_exp, c_exp, params, r2):
    """Generate and display the fitting plot."""
    cw, kw, cd, kd = params

    t_smooth = np.linspace(0, max(t_exp), 200)
    c_smooth = extraction_model(t_smooth, cw, kw, cd, kd)

    t_future = np.arange(0, 181, 5)
    c_future = extraction_model(t_future, cw, kw, cd, kd)

    plt.figure(figsize=(9, 6))
    plt.scatter(t_exp, c_exp, label="Experimental data", color="red",
                s=60, zorder=3)
    plt.plot(t_smooth, c_smooth, label="Fitted curve", linestyle="-",
             color="blue", linewidth=2)
    plt.plot(t_future, c_future, "--", color="green",
             label="Prediction (to 180 min)", alpha=0.7)
    plt.xlabel("Time (min)", fontsize=12)
    plt.ylabel("Cumulative extraction yield (mg/g)", fontsize=12)
    plt.title("Biexponential washing-diffusion extraction kinetics",
              fontsize=14)
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.6)

    textstr = (f"$c_w$ = {cw:.1f} mg/g\n"
               f"$k_w$ = {kw:.4f} min$^{{-1}}$\n"
               f"$c_d$ = {cd:.1f} mg/g\n"
               f"$k_d$ = {kd:.4f} min$^{{-1}}$\n"
               f"$R^2$ = {r2:.4f}")
    plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes,
             verticalalignment="top",
             bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    plt.tight_layout()
    plt.show()


def save_results(params, r2, output_dir):
    """Save fitted parameters and predictions to CSV files."""
    cw, kw, cd, kd = params

    params_df = pd.DataFrame([[cw, kw, cd, kd]],
                             columns=["cw (mg/g)", "kw (1/min)",
                                      "cd (mg/g)", "kd (1/min)"])
    params_df.to_csv(os.path.join(output_dir, "fitted_parameters.csv"),
                     index=False)

    t_full = np.arange(0, 181, 1)
    c_full = extraction_model(t_full, cw, kw, cd, kd)
    pred_df = pd.DataFrame({"time_min": t_full,
                            "predicted_yield_mg_per_g": c_full})
    pred_df.to_csv(os.path.join(output_dir, "predicted_yield.csv"),
                   index=False)

    print(f"\nResults saved to '{output_dir}/'")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Fit crocin I extraction kinetics using a "
                    "washing-diffusion (biexponential) model.")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to CSV file with experimental data. "
                             "Columns: time_min, crocin_yield_mg_per_g. "
                             "If not provided, built-in example data is used.")
    parser.add_argument("--output-dir", type=str, default=".",
                        help="Directory to save output CSV files (default: current dir).")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip the interactive plot window.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    if args.data:
        print(f"Loading data from: {args.data}")
        t_exp, c_exp = load_data(args.data)
    else:
        print("Using built-in example data (CO2/DES, 40 degC, 10 MPa).")
        t_exp, c_exp = DEFAULT_T, DEFAULT_C

    # Fit
    try:
        params, cov, r2 = fit_model(t_exp, c_exp)
    except Exception as e:
        print(f"Fitting failed: {e}", file=sys.stderr)
        sys.exit(1)

    print_results(params, cov, r2)

    # Plot
    if not args.no_plot:
        plot_results(t_exp, c_exp, params, r2)

    # Save
    save_results(params, r2, args.output_dir)


if __name__ == "__main__":
    main()
