#!/usr/bin/env python3
"""
SLA vs. atmospheric CO2 – linear regression per fertilizer treatment,
comparing limed (L) and unlimed (U) subplots.

Expected CSV layout (column ORDER matters, header names may differ):
    A: Year / date
    B: Plot label
    C: Fertilizer treatment
    D: Lime status (L = limed, U = unlimed)
    E: Atmospheric CO2 (x-axis)
    F: Specific leaf area, SLA (y-axis)

Missing values written as "NA" (or empty) are dropped per regression.

Usage:
    python src/sla_regression.py                      # every .csv in data/ -> results/
    python src/sla_regression.py my.csv               # specific file(s)
    python src/sla_regression.py my.csv -o out_dir    # custom output folder

Outputs (per input file, in results/<file name>/):
    plot_<treatment>.png        one figure per fertilizer treatment
    all_treatments.png          all treatments in one grid
    regression_results.csv      slope, intercept, R², p, n ... per treatment × lime
    lime_comparison.csv         test whether limed and unlimed slopes/intercepts differ
"""

import argparse
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # script lives in <project>/src
DATA_DIR = PROJECT_ROOT / "data"

STD_COLS =["year", "plot", "treatment", "lime", "co2", "sla"]
LIME_LABELS = {"L": "Limed", "U": "Unlimed"}
LIME_COLORS = {"L": "#1f77b4", "U": "#d62728"}
LIME_MARKERS = {"L": "o", "U": "s"}
X_LABEL = "Atmospheric CO$_2$ (ppm)"
Y_LABEL = "SLA (cm$^2$ g$^{-1}$)"
CI_LEVEL = 0.95  # confidence band around regression lines


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def load_data(path: Path) -> pd.DataFrame:
    """Read the CSV, rename the first six columns to standard names, clean types."""
    df = pd.read_csv(path, na_values=["NA", "na", "N/A", ""], sep=None, engine="python")
    if df.shape[1] < 6:
        raise ValueError(f"{path} has {df.shape[1]} columns, expected at least 6.")
    original_names = list(df.columns[:6])
    df = df.iloc[:, :6].copy()
    df.columns = STD_COLS

    df["treatment"] = df["treatment"].astype(str).str.strip()
    df["lime"] = df["lime"].astype(str).str.strip().str.upper()
    df["co2"] = pd.to_numeric(df["co2"], errors="coerce")
    df["sla"] = pd.to_numeric(df["sla"], errors="coerce")
    df.attrs["original_names"] = original_names
    return df


def pretty_treatment(name: str) -> str:
    """Make treatment codes a bit more readable for plot titles."""
    return name.replace("_", " ")


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def fit_regression(x: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least-squares fit y = a + b*x with summary statistics."""
    n = len(x)
    if n < 3:
        return {"n": n}
    res = stats.linregress(x, y)
    t_crit = stats.t.ppf(0.5 + CI_LEVEL / 2, n - 2)
    return {
        "n": n,
        "slope": res.slope,
        "slope_se": res.stderr,
        "slope_ci_low": res.slope - t_crit * res.stderr,
        "slope_ci_high": res.slope + t_crit * res.stderr,
        "intercept": res.intercept,
        "intercept_se": res.intercept_stderr,
        "r": res.rvalue,
        "r_squared": res.rvalue**2,
        "p_value": res.pvalue,
    }


def confidence_band(x, y, x_grid):
    """Confidence band for the fitted mean line."""
    n = len(x)
    res = stats.linregress(x, y)
    y_hat = res.intercept + res.slope * x
    s = np.sqrt(np.sum((y - y_hat) ** 2) / (n - 2))
    t_crit = stats.t.ppf(0.5 + CI_LEVEL / 2, n - 2)
    se_fit = s * np.sqrt(1 / n + (x_grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
    fit = res.intercept + res.slope * x_grid
    return fit, fit - t_crit * se_fit, fit + t_crit * se_fit


def compare_lime(sub: pd.DataFrame) -> dict:
    """
    ANCOVA-style test within one treatment:
        sla ~ co2 * lime
    - interaction term (co2:lime) -> do limed/unlimed SLOPES differ?
    - lime term in additive model  -> do limed/unlimed LEVELS differ (same slope)?
    """
    sub = sub.dropna(subset=["co2", "sla"])
    if sub["lime"].nunique() < 2 or len(sub) < 6:
        return {}
    full = smf.ols("sla ~ co2 * C(lime)", data=sub).fit()
    additive = smf.ols("sla ~ co2 + C(lime)", data=sub).fit()
    inter_term = [t for t in full.params.index if ":" in t][0]
    lime_term = [t for t in additive.params.index if t.startswith("C(lime)")][0]
    return {
        "slope_difference": full.params[inter_term],
        "p_slope_difference": full.pvalues[inter_term],
        "intercept_shift_same_slope": additive.params[lime_term],
        "p_intercept_shift": additive.pvalues[lime_term],
        "reference_level": sorted(sub["lime"].unique())[0],
        "n_total": int(full.nobs),
    }


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def plot_treatment(ax, sub: pd.DataFrame, treatment: str, comparison: dict, show_ci=True):
    x_min, x_max = sub["co2"].min(), sub["co2"].max()
    x_grid = np.linspace(x_min, x_max, 200)
    legend_lines = []

    for lime in sorted(sub["lime"].unique()):
        d = sub[sub["lime"] == lime].dropna(subset=["co2", "sla"])
        color = LIME_COLORS.get(lime, None)
        label = LIME_LABELS.get(lime, lime)
        ax.scatter(d["co2"], d["sla"], color=color, marker=LIME_MARKERS.get(lime, "o"),
                   s=28, alpha=0.75, edgecolor="white", linewidth=0.5, zorder=3)
        if len(d) < 3:
            continue
        r = fit_regression(d["co2"].values, d["sla"].values)
        fit, lo, hi = confidence_band(d["co2"].values, d["sla"].values, x_grid)
        line, = ax.plot(x_grid, fit, color=color, linewidth=2, zorder=4)
        if show_ci:
            ax.fill_between(x_grid, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
        line.set_label(
            f"{label}: y = {r['slope']:.3f}x + {r['intercept']:.1f}\n"
            f"    R² = {r['r_squared']:.2f}, {p_text(r['p_value'])}, n = {r['n']}"
        )
        legend_lines.append(line)

    title = pretty_treatment(treatment)
    plots = sub["plot"].dropna().unique()
    if len(plots):
        title += f"  (Plot {', '.join(map(str, plots))})"
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.grid(alpha=0.3, linewidth=0.5)
    ax.legend(handles=legend_lines, fontsize=8, loc="upper right", frameon=True, framealpha=0.85)

    if comparison:
        ax.text(0.02, 0.03,
                f"Slope difference L vs U: {p_text(comparison['p_slope_difference'])}",
                transform=ax.transAxes, fontsize=8, color="0.3",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", pad=2))


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------
def analyse_file(csv_path: Path, out_root: Path, show_ci=True, dpi=200):
    df = load_data(csv_path)
    out_dir = out_root / csv_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    treatments = list(dict.fromkeys(df["treatment"]))  # keep file order
    print(f"\n{csv_path.name}: {len(df)} rows, {len(treatments)} fertilizer treatments, "
          f"{df['sla'].isna().sum()} missing SLA values")

    reg_rows, cmp_rows = [], []

    # Shared y-limits so treatments can be compared visually
    y_pad = 0.05 * (df["sla"].max() - df["sla"].min())
    y_lim = (df["sla"].min() - y_pad, df["sla"].max() + y_pad)

    # Grid figure with all treatments
    n = len(treatments)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig_all, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4.6 * nrows), squeeze=False)

    for i, treatment in enumerate(treatments):
        sub = df[df["treatment"] == treatment]

        for lime in sorted(sub["lime"].unique()):
            d = sub[sub["lime"] == lime].dropna(subset=["co2", "sla"])
            r = fit_regression(d["co2"].values, d["sla"].values)
            reg_rows.append({"treatment": treatment,
                             "plot": ", ".join(map(str, sub["plot"].unique())),
                             "lime": lime, **r})

        comparison = compare_lime(sub)
        if comparison:
            cmp_rows.append({"treatment": treatment, **comparison})

        # Individual figure
        fig, ax = plt.subplots(figsize=(7, 5))
        plot_treatment(ax, sub, treatment, comparison, show_ci)
        ax.set_ylim(y_lim)
        fig.tight_layout()
        fig.savefig(out_dir / f"plot_{safe_filename(treatment)}.png", dpi=dpi)
        plt.close(fig)

        # Panel in grid figure
        ax_g = axes[i // ncols][i % ncols]
        plot_treatment(ax_g, sub, treatment, comparison, show_ci)
        ax_g.set_ylim(y_lim)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig_all.suptitle("SLA vs. atmospheric CO$_2$ – limed vs. unlimed by fertilizer treatment",
                     fontsize=14, fontweight="bold")
    fig_all.tight_layout(rect=[0, 0, 1, 0.97])
    fig_all.savefig(out_dir / "all_treatments.png", dpi=dpi)
    plt.close(fig_all)

    reg_df = pd.DataFrame(reg_rows)
    cmp_df = pd.DataFrame(cmp_rows)
    reg_df.to_csv(out_dir / "regression_results.csv", index=False)
    cmp_df.to_csv(out_dir / "lime_comparison.csv", index=False)

    # Console summary
    with pd.option_context("display.width", 160, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        print("\nRegression per treatment × lime:")
        print(reg_df[["treatment", "lime", "n", "slope", "slope_se", "r_squared", "p_value"]]
              .to_string(index=False))
        if not cmp_df.empty:
            print("\nLimed vs. unlimed (ANCOVA, sla ~ co2 * lime):")
            print(cmp_df[["treatment", "slope_difference", "p_slope_difference",
                          "intercept_shift_same_slope", "p_intercept_shift"]].to_string(index=False))
    print(f"\nResults written to: {out_dir.resolve()}")
    return reg_df, cmp_df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="*", type=Path,
                        help="input CSV file(s) (default: every .csv in <project>/data)")
    parser.add_argument("-o", "--out", type=Path, default=PROJECT_ROOT / "results",
                        help="output folder (default: <project>/results)")
    parser.add_argument("--no-ci", action="store_true", help="hide 95%% confidence bands")
    parser.add_argument("--dpi", type=int, default=200, help="image resolution (default 200)")
    args = parser.parse_args()

    csv_files = args.csv or sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        parser.error(f"no CSV files given and none found in {DATA_DIR}")

    for csv_path in csv_files:
        analyse_file(csv_path, args.out, show_ci=not args.no_ci, dpi=args.dpi)


if __name__ == "__main__":
    main()
