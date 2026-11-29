#!/usr/bin/env python3
"""
Step 2 of 2: regressions of Na, Vcmax and Jmax against atmospheric CO2
(limed vs. unlimed per fertilizer treatment), from the CSV file written by
leaf_photosynthesis_calc.py – after you checked / edited it.

Input CSV layout (13 columns, ORDER matters, header names may differ):
    A Year, B Plot, C Fertilizer treatment, D Lime (L/U), E Atmospheric CO2 (ppm),
    F δ13C atm, G Foliar N, H SLA, I δ13C plant, J iWUE,
    K Na (g N m⁻²), L Vcmax (µmol m⁻² s⁻¹), M Jmax (µmol m⁻² s⁻¹)

Faulty values set to N/A (or NA, or empty) are left out of the regression. Each of
Na, Vcmax and Jmax is used as it is in the file: setting only Na of a row to N/A
does not remove that row from the Vcmax and Jmax plots.

Usage:
    python src/leaf_photosynthesis_regression.py           # input / output_dir from config.toml
    python src/leaf_photosynthesis_regression.py my.csv -o out_dir
    python src/leaf_photosynthesis_regression.py --ci      # with 95 % confidence bands

Outputs (in output_dir):
    Na/, Vcmax/, Jmax/    each: plot_<treatment>.png, all_treatments.png,
                          regression_results.csv (incl. total % change, percent_change),
                          lime_comparison.csv
"""

import argparse

from regression_core import add_common_args, analyse_variable, load_inputs, output_dirs

NAME = "leaf_photosynthesis_regression"  # section in config.toml
COLUMNS = ["year", "plot", "treatment", "lime", "co2",
           "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue", "Na", "Vcmax", "Jmax"]
NUMERIC = ["co2", "Na", "Vcmax", "Jmax"]

X_LABEL = "Atmospheric CO$_2$ (ppm)"
ANALYSES = [
    # (column, y-axis label, output sub-folder, figure title, y-axis range)
    # y-axis range: (min, max), or None for an automatic range
    ("Na", "N$_a$ (g N m$^{-2}$)", "Na",
     "Leaf nitrogen per area vs. atmospheric CO$_2$ – limed vs. unlimed", (0.5, 3.6)),
    ("Vcmax", "V$_{cmax}$ (µmol m$^{-2}$ s$^{-1}$)", "Vcmax",
     "V$_{cmax}$ vs. atmospheric CO$_2$ – limed vs. unlimed", (20, 160)),
    ("Jmax", "J$_{max}$ (µmol m$^{-2}$ s$^{-1}$)", "Jmax",
     "J$_{max}$ vs. atmospheric CO$_2$ – limed vs. unlimed", (50, 300)),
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
            print(f"  {col}: {df[col].isna().sum()} N/A values")
            analyse_variable(df, "co2", col, X_LABEL, y_label, out_root / folder, title,
                             show_ci=args.ci, dpi=args.dpi, y_limits=y_limits)
        print(f"\nResults written to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
