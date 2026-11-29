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

Faulty / missing values written as N/A (or NA, or empty) are left out of the regression.

Usage:
    python src/sla_regression.py                      # input / output_dir from config.toml [sla_regression]
    python src/sla_regression.py my.csv -o out_dir    # override config
    python src/sla_regression.py --ci                 # with 95 % confidence bands

Outputs (in output_dir):
    plot_<treatment>.png        one figure per fertilizer treatment
                                (solid line: p <= 0.05, dotted line: p > 0.05)
    all_treatments.png          all treatments in one grid
    regression_results.csv      slope, intercept, R², p, n and total % change
                                (percent_change) per treatment × lime
    lime_comparison.csv         test whether limed and unlimed slopes/intercepts differ
"""

import argparse

from regression_core import add_common_args, analyse_variable, load_inputs, output_dirs

NAME = "sla_regression"  # section in config.toml
COLUMNS = ["year", "plot", "treatment", "lime", "co2", "sla"]
NUMERIC = ["co2", "sla"]

X_LABEL = "Atmospheric CO$_2$ (ppm)"
Y_LABEL = "SLA (cm$^2$ g$^{-1}$)"

# y-axis range of all SLA plots (min, max); None = automatic
Y_LIMITS = (75, 175)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    files = load_inputs(args.csv, NAME, COLUMNS, NUMERIC)
    for (path, df), out_dir in zip(files, output_dirs(files, args.out, NAME)):
        print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments, "
              f"{df['sla'].isna().sum()} missing SLA values")
        analyse_variable(df, "co2", "sla", X_LABEL, Y_LABEL, out_dir,
                         title="SLA vs. atmospheric CO$_2$ – limed vs. unlimed by fertilizer treatment",
                         show_ci=args.ci, dpi=args.dpi, y_limits=Y_LIMITS)
        print(f"Results written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
