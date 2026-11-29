#!/usr/bin/env python3
"""
SLA vs. atmospheric CO2 – linear regression per fertilizer treatment,
comparing limed (L) and unlimed (U) subplots.

Expected CSV layout (6 columns, ORDER matters, header names may differ):
    A: Year
    B: Plot label
    C: Fertilizer treatment
    D: Lime status (L = limed, U = unlimed)
    E: Atmospheric CO2 (x-axis)
    F: Specific leaf area, SLA (y-axis)

Missing values written as "NA" (or empty) are dropped per regression.

Usage:
    python src/sla_regression.py                      # files from config.toml (or every 6-column .csv in the data folder)
    python src/sla_regression.py my.csv               # specific file(s)
    python src/sla_regression.py my.csv -o out_dir --ci

Outputs (per input file, in <results_dir>/<file name>/;
results_dir is set in config.toml, default: <data folder>/results):
    plot_<treatment>.png        one figure per fertilizer treatment
                                (solid line: p <= 0.05, dotted line: p > 0.05,
                                 total % change of each line written inside the frame)
    all_treatments.png          all treatments in one grid
    regression_results.csv      slope, intercept, R², p, n, % change ... per treatment × lime
    lime_comparison.csv         test whether limed and unlimed slopes/intercepts differ
"""

import argparse

from regression_core import add_common_args, analyse_variable, find_csv_files

COLUMNS = ["year", "plot", "treatment", "lime", "co2", "sla"]
NUMERIC = ["co2", "sla"]

X_LABEL = "Atmospheric CO$_2$ (ppm)"
Y_LABEL = "SLA (cm$^2$ g$^{-1}$)"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    files = find_csv_files(args.csv, COLUMNS, NUMERIC, config_key="sla_files")
    if not files:
        parser.error("no matching 6-column CSV files found")

    for path, df in files:
        print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments, "
              f"{df['sla'].isna().sum()} missing SLA values")
        out_dir = args.out / path.stem
        analyse_variable(df, "co2", "sla", X_LABEL, Y_LABEL, out_dir,
                         title="SLA vs. atmospheric CO$_2$ – limed vs. unlimed by fertilizer treatment",
                         show_ci=args.ci, dpi=args.dpi, show_pct=True)
        print(f"Results written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
