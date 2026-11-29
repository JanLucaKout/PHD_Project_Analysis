#!/usr/bin/env python3
"""
Carbon isotope / water-use efficiency vs. atmospheric CO2 – linear regression per
fertilizer treatment, comparing limed (L) and unlimed (U) subplots.

Two analyses per treatment:
    1. δ13C of plant matter  vs. atmospheric CO2
    2. Intrinsic water-use efficiency (iWUE)  vs. atmospheric CO2

Expected CSV layout (10 columns, ORDER matters, header names may differ):
    A: Year
    B: Plot label
    C: Fertilizer treatment
    D: Lime status (L = limed, U = unlimed)
    E: Atmospheric CO2 (ppm)                 -> x-axis
    F: δ13C of atmospheric CO2 (‰)           (loaded, not plotted)
    G: Foliar nitrogen (mg)                  (loaded, not plotted)
    H: Specific leaf area (cm² g⁻¹)          (loaded, not plotted)
    I: δ13C of plant matter (‰)              -> y-axis, analysis 1
    J: Intrinsic water-use efficiency (µmol mol⁻¹) -> y-axis, analysis 2

Missing values written as "NA" (or empty) are dropped per regression.

Usage:
    python src/isotope_regression.py                  # files from config.toml (or every 10-column .csv in the data folder)
    python src/isotope_regression.py my.csv           # specific file(s)
    python src/isotope_regression.py my.csv -o out_dir --ci

Outputs (per input file, in <results_dir>/<file name>/<analysis>/;
results_dir is set in config.toml, default: <data folder>/results):
    d13C_plant/   and   iWUE/   each containing
        plot_<treatment>.png      one figure per fertilizer treatment
                                  (solid line: p <= 0.05, dotted line: p > 0.05)
        all_treatments.png        all treatments in one grid
        regression_results.csv    slope, intercept, R², p, n ... per treatment × lime
        lime_comparison.csv       test whether limed and unlimed slopes/intercepts differ
"""

import argparse

from regression_core import add_common_args, analyse_variable, find_csv_files

COLUMNS = ["year", "plot", "treatment", "lime", "co2",
           "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]
NUMERIC = ["co2", "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]

X = "co2"
X_LABEL = "Atmospheric CO$_2$ (ppm)"

# Analyses to run: (column, y-axis label, output sub-folder, figure title, show % change)
# show % change = True writes the total % change of each regression line (first to
# last CO2 value) at the right edge of the plot, in the line's color.
# To plot another column against CO2 (e.g. foliar_n, sla, d13c_atm), add a line here.
ANALYSES = [
    ("d13c_plant", "δ$^{13}$C (‰)", "d13C_plant",
     "δ$^{13}$C vs. atmospheric CO$_2$ – limed vs. unlimed", True),
    ("iwue", "iWUE (µmol mol$^{-1}$)", "iWUE",
     "Intrinsic water-use efficiency vs. atmospheric CO$_2$ – limed vs. unlimed", True),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    files = find_csv_files(args.csv, COLUMNS, NUMERIC, config_key="isotope_files")
    if not files:
        parser.error("no matching 10-column CSV files found")

    for path, df in files:
        print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments")
        for col, y_label, folder, title, show_pct in ANALYSES:
            print(f"  {col}: {df[col].isna().sum()} missing values")
            out_dir = args.out / path.stem / folder
            analyse_variable(df, X, col, X_LABEL, y_label, out_dir, title,
                             show_ci=args.ci, dpi=args.dpi, show_pct=show_pct)
        print(f"\nResults written to: {(args.out / path.stem).resolve()}")


if __name__ == "__main__":
    main()
