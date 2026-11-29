#!/usr/bin/env python3
"""
CSV garbler – turn a real data file into a fake one with the SAME STRUCTURE
but NONE of the real measurements, so it can be shared safely (e.g. to develop
or debug the analysis scripts).

What is KEPT (structure):
    - header, column order, number of rows, row order
    - "key" columns: text columns (treatment, lime ...) and whole-number columns
      (year, plot ...) – unless you change this with --keep / --garble
    - roughly the share of missing values per column (positions are random)

What is REPLACED (all other numeric columns):
    - every value is newly generated random data. Nothing is computed from the
      real values except a deliberately blurred, rounded value range per column
      (use --no-range to drop even that). There is no key and no seed, so the
      original values cannot be recovered from the output.
    - to make plots look realistic, each garbled column gets a RANDOM trend over
      the year column (direction and strength are random, not taken from the data).

Usage:
    python src/garble_csv.py "C:\\...\\PHD Data\\isotopes.csv"
        -> writes isotopes_garbled.csv next to the input file
    python src/garble_csv.py input.csv -o fake.csv
    python src/garble_csv.py input.csv --keep E          # also keep column E unchanged
    python src/garble_csv.py input.csv --garble Plot     # also garble column "Plot"
    python src/garble_csv.py input.csv --anonymize-labels  # text -> Group_A, Group_B ...
    python src/garble_csv.py input.csv --no-range        # values not even in the real range

Columns can be given by header name or by letter (A, B, C ...).
ALWAYS look at the summary and the output file before sharing it.
"""

import argparse
import secrets
import string
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NA_VALUES = ["NA", "na", "N/A", "NaN", ""]


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def column_letter(i: int) -> str:
    letters = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        letters = string.ascii_uppercase[r] + letters
    return letters


def resolve_columns(names, df) -> set:
    """Turn header names or Excel letters into column names."""
    cols = list(df.columns)
    letters = {column_letter(i): c for i, c in enumerate(cols)}
    result = set()
    for n in names or []:
        if n in cols:
            result.add(n)
        elif n.upper() in letters:
            result.add(letters[n.upper()])
        else:
            sys.exit(f"Unknown column '{n}'. Columns: "
                     + ", ".join(f"{column_letter(i)}={c}" for i, c in enumerate(cols)))
    return result


def is_whole_number_column(s: pd.Series) -> bool:
    v = s.dropna()
    return len(v) > 0 and np.all(np.isclose(v, np.round(v)))


def decimals_used(raw: pd.Series) -> int:
    """Typical number of decimal places in the original text (capped at 8)."""
    txt = raw.dropna().astype(str)
    dec = txt.str.split(".").str[1].str.len().fillna(0)
    return int(min(dec.median() if len(dec) else 2, 8))


def blurred_range(v: pd.Series, rng) -> tuple[float, float]:
    """
    Range for the fake values: the real min/max, widened/shifted by a random
    10–30 % and rounded to 2 significant digits. Only this blurred range
    is taken from the real data.
    """
    lo, hi = float(v.min()), float(v.max())
    span = (hi - lo) or abs(hi) or 1.0
    lo -= span * rng.uniform(0.10, 0.30)
    hi += span * rng.uniform(0.10, 0.30)

    def round_sig(x):
        if x == 0:
            return 0.0
        return float(f"{x:.2g}")

    lo, hi = round_sig(lo), round_sig(hi)
    if lo == hi:
        hi = lo + (abs(lo) or 1.0)
    return lo, hi


def _same_per_time(values: pd.Series, times: pd.Series) -> bool:
    """True if the column has one single value per year (e.g. atmospheric CO2)."""
    d = pd.DataFrame({"v": values, "t": times}).dropna()
    return len(d) > 0 and d["t"].nunique() < len(d) and (d.groupby("t")["v"].nunique() <= 1).all()


def find_trend_column(df, keep_cols):
    """A kept whole-number column with many values (the year) to build trends on."""
    for c in df.columns:
        if c in keep_cols and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10:
            return c
    return None


def find_group_columns(df, keep_cols, trend_col):
    """Kept columns with few distinct values (plot, treatment, lime) form the groups."""
    return [c for c in df.columns
            if c in keep_cols and c != trend_col and df[c].nunique() <= 50]


# ----------------------------------------------------------------------------
# Garbling
# ----------------------------------------------------------------------------
def garble(df_raw: pd.DataFrame, keep_extra, garble_extra, anonymize_labels, use_range):
    rng = np.random.default_rng(secrets.randbits(128))  # fresh, unrecorded seed
    df = df_raw.copy()
    numeric = {}
    for c in df.columns:
        conv = pd.to_numeric(df[c], errors="coerce")
        # numeric if (almost) every non-missing entry is a number
        if df[c].notna().sum() and conv.notna().sum() >= 0.95 * df[c].notna().sum():
            numeric[c] = conv

    # Decide which columns to keep
    keep = set()
    for c in df.columns:
        if c not in numeric:
            keep.add(c)                      # text: treatment, lime ...
        elif is_whole_number_column(numeric[c]):
            keep.add(c)                      # year, plot ...
    keep |= keep_extra
    keep -= garble_extra
    garbled_cols = [c for c in df.columns if c not in keep]
    bad = [c for c in garbled_cols if c not in numeric]
    if bad:
        sys.exit(f"Cannot garble text column(s) {bad}; use --anonymize-labels for text.")

    out = df.copy()
    trend_col = find_trend_column(df.assign(**numeric), keep)
    group_cols = find_group_columns(df, keep, trend_col)
    if trend_col is not None:
        t = numeric[trend_col]
        t_norm = ((t - t.min()) / ((t.max() - t.min()) or 1)).fillna(0.5).to_numpy()
    else:
        t_norm = np.linspace(0, 1, len(df))
    groups = (df.groupby(group_cols, sort=False, dropna=False).ngroup().to_numpy()
              if group_cols else np.zeros(len(df), dtype=int))

    report = []
    for c in garbled_cols:
        real = numeric[c]
        lo, hi = blurred_range(real.dropna(), rng) if use_range else (0.0, 100.0)
        span = hi - lo
        values = np.empty(len(df))
        if trend_col is not None and _same_per_time(real, numeric[trend_col]):
            # e.g. atmospheric CO2: one value per year, shared by all plots
            # -> one random series over the years (rising or falling), same for every row
            times = numeric[trend_col]
            uniq = np.sort(times.dropna().unique())
            u_norm = (uniq - uniq.min()) / ((uniq.max() - uniq.min()) or 1)
            direction = rng.choice([-1, 1])
            series = (lo + 0.15 * span + (u_norm if direction > 0 else 1 - u_norm)
                      * 0.7 * span + rng.normal(0, 0.01 * span, len(uniq)))
            lookup = dict(zip(uniq, series))
            values[:] = times.map(lookup).to_numpy(dtype=float)
            kind = "one random value per year (shared by all rows of that year)"
        else:
            kind = None
        for g in (np.unique(groups) if kind is None else []):
            idx = groups == g
            center = rng.uniform(lo + 0.3 * span, hi - 0.3 * span)
            slope = rng.uniform(-0.35, 0.35) * span           # random trend over the years
            noise = rng.uniform(0.03, 0.12) * span
            values[idx] = center + slope * (t_norm[idx] - 0.5) + rng.normal(0, noise, idx.sum())
        values = np.clip(values, lo, hi)

        # same share of missing values, at random positions
        n_missing = int(real.isna().sum())
        if n_missing:
            values[rng.choice(len(df), n_missing, replace=False)] = np.nan

        dec = decimals_used(df[c])
        out[c] = pd.Series(np.round(values, dec), index=df.index)
        report.append((c, "GARBLED", f"random values in {lo:g} … {hi:g}, {n_missing} missing"
                       + (f"; {kind}" if kind else "")))

    for c in df.columns:
        if c in keep:
            note = "kept unchanged"
            if c == trend_col:
                note += " (used as time axis for random trends)"
            if anonymize_labels and c not in numeric:
                codes = {v: f"Group_{column_letter(i)}" for i, v in
                         enumerate(pd.unique(df[c].dropna()))}
                # keep short codes like L/U (lime) as they are
                if all(len(str(v)) > 2 for v in codes):
                    out[c] = df[c].map(codes)
                    note = "labels anonymized (Group_A, Group_B ...)"
            report.append((c, "KEPT" if "anonymized" not in note else "RENAMED", note))

    order = {c: i for i, c in enumerate(df.columns)}
    report.sort(key=lambda r: order[r[0]])
    return out, report


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="real input CSV file")
    parser.add_argument("-o", "--out", type=Path,
                        help="output file (default: <input>_garbled.csv next to the input)")
    parser.add_argument("--keep", nargs="+", metavar="COL",
                        help="extra columns to keep unchanged (name or letter)")
    parser.add_argument("--garble", nargs="+", metavar="COL",
                        help="numeric columns to garble although they would be kept")
    parser.add_argument("--anonymize-labels", action="store_true",
                        help="replace text labels (e.g. treatment names) by Group_A, Group_B ...")
    parser.add_argument("--no-range", action="store_true",
                        help="do not use the real value range at all (fake values in 0 … 100)")
    args = parser.parse_args()

    # Read everything as text first, so values are written back exactly as they were
    df = pd.read_csv(args.csv, dtype=str, keep_default_na=False, na_values=NA_VALUES,
                     sep=None, engine="python")
    out_path = args.out or args.csv.with_name(f"{args.csv.stem}_garbled.csv")
    if out_path.resolve() == args.csv.resolve():
        sys.exit("Output file would overwrite the input file.")

    garbled, report = garble(df, resolve_columns(args.keep, df), resolve_columns(args.garble, df),
                             args.anonymize_labels, not args.no_range)
    garbled.to_csv(out_path, index=False, na_rep="NA", lineterminator="\r\n")

    print(f"\n{args.csv.name}: {len(df)} rows, {len(df.columns)} columns\n")
    for i, (c, status, note) in enumerate(report):
        print(f"  {column_letter(i):>2}  {c:<35} {status:<8} {note}")
    print(f"\nWritten: {out_path}")
    print("Check the KEPT columns above and the file itself before sharing it.")


if __name__ == "__main__":
    main()
