#!/usr/bin/env python3
"""
Carbon isotope / water-use efficiency vs. atmospheric CO2 – linear regression per
fertilizer treatment, comparing limed (L) and unlimed (U) subplots.

Three analyses per treatment:
    1. δ13C of plant matter  vs. atmospheric CO2
    2. Intrinsic water-use efficiency (iWUE)  vs. atmospheric CO2
    3. Foliar nitrogen  vs. atmospheric CO2

Expected CSV layout (10 columns, ORDER matters, header names may differ):
    A: Year
    B: Plot label
    C: Fertilizer treatment
    D: Lime status (L = limed, U = unlimed)
    E: Atmospheric CO2 (ppm)                 -> x-axis
    F: δ13C of atmospheric CO2 (‰)           (loaded, not plotted)
    G: Foliar nitrogen (mg)                  -> y-axis, analysis 3
    H: Specific leaf area (cm² g⁻¹)          (loaded, not plotted)
    I: δ13C of plant matter (‰)              -> y-axis, analysis 1
    J: Intrinsic water-use efficiency (µmol mol⁻¹) -> y-axis, analysis 2

Faulty / missing values written as N/A (or NA, or empty) are left out of the regression.

Usage:
    python src/isotope_regression.py                  # input / output_dir from config.toml [isotope_regression]
    python src/isotope_regression.py my.csv -o out_dir
    python src/isotope_regression.py --ci             # with 95 % confidence bands

Outputs (in output_dir):
    d13C_plant/,  iWUE/  and  Foliar_N/   each containing
        plot_<treatment>.png      one figure per fertilizer treatment
                                  (solid line: p <= 0.05, dotted line: p > 0.05)
        all_treatments.png        all treatments in one grid
        regression_results.csv    slope, intercept, R², p, n and total % change
                                  (percent_change) per treatment × lime
        lime_comparison.csv       test whether limed and unlimed slopes/intercepts differ
"""

import argparse

from regression_core import add_common_args, analyse_variable, load_inputs, output_dirs

NAME = "isotope_regression"  # section in config.toml
COLUMNS = ["year", "plot", "treatment", "lime", "co2",
           "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]
NUMERIC = ["co2", "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]

X = "co2"
X_LABEL = "Atmospheric CO$_2$ (ppm)"

# Analyses to run: (column, y-axis label, output sub-folder, figure title, y-axis range)
# y-axis range: (min, max), or None for an automatic range
# To plot another column against CO2 (e.g. sla, d13c_atm), add a line here.
ANALYSES = [
    ("d13c_plant", "δ$^{13}$C (‰)", "d13C_plant",
     "δ$^{13}$C vs. atmospheric CO$_2$ – limed vs. unlimed", (-32, -22)),
    ("iwue", "iWUE (µmol mol$^{-1}$)", "iWUE",
     "Intrinsic water-use efficiency vs. atmospheric CO$_2$ – limed vs. unlimed", (25, 110)),
    ("foliar_n", "Foliar N (mg)", "Foliar_N",
     "Foliar nitrogen vs. atmospheric CO$_2$ – limed vs. unlimed", (0.005, 0.045)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    files = load_inputs(args.csv, NAME, COLUMNS, NUMERIC)
    for (path, df), out_root in zip(files, output_dirs(files, args.out, NAME)):
        print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments")
        for col, y_label, folder, title, y_limits in ANALYSES:
            print(f"  {col}: {df[col].isna().sum()} missing values")
            analyse_variable(df, X, col, X_LABEL, y_label, out_root / folder, title,
                             show_ci=args.ci, dpi=args.dpi, y_limits=y_limits)
        print(f"\nResults written to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
