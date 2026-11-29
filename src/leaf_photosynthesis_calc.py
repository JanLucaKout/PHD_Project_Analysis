#!/usr/bin/env python3
"""
Step 1 of 2: calculate leaf nitrogen per area (Na), Vcmax and Jmax and save them
in a CSV file. You can then check / edit that file (e.g. set faulty values to N/A)
before running step 2, leaf_photosynthesis_regression.py.

Formulas:
    Na    = Foliar N / SLA                          g N m⁻²
    Vcmax = 50 × Na × e^(−0.0009 × (Ca − 280))      µmol m⁻² s⁻¹
    Jmax  = 1.8 × Vcmax                             µmol m⁻² s⁻¹

Units: SLA is given in cm² g⁻¹ and converted to m² g⁻¹ (× 10⁻⁴); foliar N is
converted to g N per g dry mass according to N_UNIT below. Then Na is in g N m⁻².
If foliar N, SLA or Ca of a row is N/A, Na, Vcmax and Jmax of that row are N/A.

Input CSV layout (isotope data, 10 columns, ORDER matters, header names may differ):
    A Year, B Plot, C Fertilizer treatment, D Lime (L/U), E Atmospheric CO2 (ppm),
    F δ13C atm, G Foliar N, H SLA (cm² g⁻¹), I δ13C plant, J iWUE
Used here: E (Ca), G (foliar N), H (SLA).

Output CSV (13 columns, the input format of leaf_photosynthesis_regression.py):
    the 10 input columns unchanged (A–J), then
    K Na_(gN_m2), L Vcmax_(umol_m2_s), M Jmax_(umol_m2_s)
Missing values are written as N/A.

Usage:
    python src/leaf_photosynthesis_calc.py                 # input / output from config.toml
    python src/leaf_photosynthesis_calc.py in.csv -o out.csv
    python src/leaf_photosynthesis_calc.py --overwrite     # replace an existing output file

An existing output file is NOT overwritten without --overwrite, so manual edits
(N/A for faulty points) are not lost by accident.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from regression_core import config_output_file, load_inputs

NAME = "leaf_photosynthesis_calc"  # section in config.toml
DEFAULT_OUTPUT = "leaf_photosynthesis.csv"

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

# Output columns: (internal name, header in the output CSV, decimals)
# All input columns (original header) + Na, Vcmax, Jmax -> 13 columns
OUTPUT_COLUMNS = [(c, None, None) for c in COLUMNS] + [
    ("Na", "Na_(gN_m2)", 4),
    ("Vcmax", "Vcmax_(umol_m2_s)", 3),
    ("Jmax", "Jmax_(umol_m2_s)", 3),
]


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
    out["Na"] = calc_na(df["foliar_n"], df["sla"])
    out["Vcmax"] = calc_vcmax(out["Na"], df["co2"])
    out["Jmax"] = calc_jmax(out["Vcmax"])
    return out


def check_plausibility(traits: pd.DataFrame):
    na = traits["Na"].dropna()
    print(f"  Na calculated for {len(na)} of {len(traits)} rows "
          f"({len(traits) - len(na)} N/A because foliar N, SLA or Ca is missing)")
    if na.empty:
        return
    lo, hi = NA_PLAUSIBLE
    print(f"  Na: median {na.median():.2f} g N m⁻² (range {na.min():.2f}–{na.max():.2f})")
    if not lo <= na.median() <= hi:
        print(f"  WARNING: median Na is outside the usual {lo}–{hi} g N m⁻². "
              f"Check N_UNIT (currently '{N_UNIT}') and that SLA is in cm² g⁻¹.")


def to_output_table(traits: pd.DataFrame, original_names) -> pd.DataFrame:
    """Selected columns with the original header names and rounded new values."""
    name_of = dict(zip(COLUMNS, original_names))
    table = pd.DataFrame(index=traits.index)
    for col, header, decimals in OUTPUT_COLUMNS:
        values = traits[col]
        if decimals is not None:
            values = values.round(decimals)
        table[header or name_of[col]] = values
    return table


def main():
    if N_UNIT not in N_UNIT_FACTOR:
        raise SystemExit(f"Unknown N_UNIT '{N_UNIT}', use one of {list(N_UNIT_FACTOR)}")

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="?", type=Path,
                        help="input CSV (default: input from config.toml)")
    parser.add_argument("-o", "--out", type=Path,
                        help="output CSV file (default: output from config.toml)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace the output file if it already exists")
    args = parser.parse_args()

    (path, df), = load_inputs([args.csv] if args.csv else [], NAME, COLUMNS, NUMERIC)[:1]
    out_file = args.out or config_output_file(NAME, DEFAULT_OUTPUT)
    if out_file.resolve() == path.resolve():
        raise SystemExit("The output file must not be the input file.")
    if out_file.exists() and not args.overwrite:
        raise SystemExit(f"{out_file} already exists (it may contain your manual N/A edits).\n"
                         f"Use --overwrite to replace it, or set another output in config.toml.")

    print(f"\n{path.name}: {len(df)} rows, {df['treatment'].nunique()} treatments")
    traits = compute_traits(df)
    check_plausibility(traits)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    to_output_table(traits, df.attrs["original_names"]).to_csv(out_file, index=False, na_rep="N/A")
    print(f"\nWritten: {out_file.resolve()}")
    print("Check / edit this file (faulty values -> N/A), then run leaf_photosynthesis_regression.py")


if __name__ == "__main__":
    main()
