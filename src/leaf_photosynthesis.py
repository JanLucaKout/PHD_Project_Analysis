#!/usr/bin/env python3
"""
Leaf nitrogen per area (Na), Vcmax and Jmax from foliar N, SLA and atmospheric CO2,
plus regressions against atmospheric CO2 (limed vs. unlimed per fertilizer treatment).

Formulas:
    Na    = Foliar N / SLA                          g N m⁻²
    Vcmax = 50 × Na × e^(−0.0009 × (Ca − 280))      µmol m⁻² s⁻¹
    Jmax  = 1.8 × Vcmax                             µmol m⁻² s⁻¹

Units: SLA is given in cm² g⁻¹ and converted to m² g⁻¹ (× 10⁻⁴); foliar N is
converted to g N per g dry mass according to N_UNIT below. Then Na is in g N m⁻².

Expected CSV layout (10 columns, ORDER matters, header names may differ):
    A Year, B Plot, C Fertilizer treatment, D Lime (L/U), E Atmospheric CO2 (ppm),
    F δ13C atm, G Foliar N, H SLA (cm² g⁻¹), I δ13C plant, J iWUE
Used here: E (Ca), G (foliar N), H (SLA).

Usage:
    python src/leaf_photosynthesis.py              # files from config.toml (isotope_files)
    python src/leaf_photosynthesis.py my.csv       # specific file(s)
    python src/leaf_photosynthesis.py my.csv -o out_dir --ci

Outputs (per input file, in <results_dir>/<file name>/):
    leaf_traits.csv       input data + Na, Vcmax, Jmax
    Na/, Vcmax/, Jmax/    each: plot_<treatment>.png, all_treatments.png,
                          regression_results.csv, lime_comparison.csv
"""

import argparse

import numpy as np
import pandas as pd

from regression_core import add_common_args, analyse_variable, find_csv_files

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
# Unit of the foliar N column (G):
#   "fraction"  g N per g dry mass   (e.g. 0.022 = 2.2 % N)   <- assumed default
#   "percent"   % N of dry mass      (e.g. 2.2)
#   "mg_per_g"  mg N per g dry mass  (e.g. 22)
N_UNIT = "fraction"

VCMAX_FACTOR = 50.0       # Vcmax = VCMAX_FACTOR × Na × e^(−K × (Ca − CA_REF))
K = 0.0009                # ppm⁻¹
CA_REF = 280.0            # ppm
JV_RATIO = 1.8            # Jmax = JV_RATIO × Vcmax

NA_PLAUSIBLE = (0.3, 6.0)  # g N m⁻²; median outside this range -> unit warning

COLUMNS = ["year", "plot", "treatment", "lime", "co2",
           "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]
NUMERIC = ["co2", "d13c_atm", "foliar_n", "sla", "d13c_plant", "iwue"]

N_UNIT_FACTOR = {"fraction": 1.0, "percent": 0.01, "mg_per_g": 0.001}


# ----------------------------------------------------------------------------
# Formulas
# ----------------------------------------------------------------------------
def calc_na(foliar_n, sla_cm2_per_g, n_unit=N_UNIT):
    """Na (g N m⁻²) = foliar N (g g⁻¹) / SLA (m² g⁻¹)."""
    n = np.asarray(foliar_n, dtype=float) * N_UNIT_FACTOR[n_unit]
    sla_m2 = np.asarray(sla_cm2_per_g, dtype=float) * 1e-4
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(sla_m2 > 0, n / sla_m2, np.nan)


def calc_vcmax(na, ca):
    """Vcmax (µmol m⁻² s⁻¹) = 50 × Na × e^(−0.0009 × (Ca − 280))."""
    return VCMAX_FACTOR * np.asarray(na) * np.exp(-K * (np.asarray(ca) - CA_REF))


def calc_jmax(vcmax):
    """Jmax (µmol m⁻² s⁻¹) = 1.8 × Vcmax."""
    return JV_RATIO * np.asarray(vcmax)


def compute_traits(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Na_gN_m2"] = calc_na(df["foliar_n"], df["sla"])
    out["Vcmax"] = calc_vcmax(out["Na_gN_m2"], df["co2"])
    out["Jmax"] = calc_jmax(out["Vcmax"])
    return out


def check_plausibility(traits: pd.DataFrame, name: str):
    na = traits["Na_gN_m2"].dropna()
    if na.empty:
        print(f"  WARNING ({name}): no Na could be calculated (foliar N or SLA missing?)")
        return
    lo, hi = NA_PLAUSIBLE
    print(f"  Na: median {na.median():.2f} g N m⁻² (range {na.min():.2f}–{na.max():.2f})")
    if not lo <= na.median() <= hi:
        print(f"  WARNING: median Na is outside the usual {lo}–{hi} g N m⁻². "
              f"Check N_UNIT (currently '{N_UNIT}') and that SLA is in cm² g⁻¹.")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
X_LABEL = "Atmospheric CO$_2$ (ppm)"
ANALYSES = [
    # (column, y-axis label, output sub-folder, figure title)
    ("Na_gN_m2", "N$_a$ (g N m$^{-2}$)", "Na",
     "Leaf nitrogen per area vs. atmospheric CO$_2$ – limed vs. unlimed"),
    ("Vcmax", "V$_{cmax}$ (µmol m$^{-2}$ s$^{-1}$)", "Vcmax",
     "V$_{cmax}$ vs. atmospheric CO$_2$ – limed vs. unlimed"),
    ("Jmax", "J$_{max}$ (µmol m$^{-2}$ s$^{-1}$)", "Jmax",
     "J$_{max}$ vs. atmospheric CO$_2$ – limed vs. unlimed"),
]


def main():
    if N_UNIT not in N_UNIT_FACTOR:
        raise SystemExit(f"Unknown N_UNIT '{N_UNIT}', use one of {list(N_UNIT_FACTOR)}")

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(parser)
    args = parser.parse_args()

    files = find_csv_files(args.csv, COLUMNS, NUMERIC, config_key="isotope_files")
    if not files:
        parser.error("no matching 10-column CSV files found")

    for path, df in files:
        print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments")
        traits = compute_traits(df)
        check_plausibility(traits, path.name)

        out_root = args.out / path.stem
        out_root.mkdir(parents=True, exist_ok=True)
        traits.to_csv(out_root / "leaf_traits.csv", index=False)

        for col, y_label, folder, title in ANALYSES:
            analyse_variable(traits, "co2", col, X_LABEL, y_label, out_root / folder, title,
                             show_ci=args.ci, dpi=args.dpi, show_pct=True)
        print(f"\nResults written to: {out_root.resolve()}")


if __name__ == "__main__":
    main()
