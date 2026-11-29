"""
Shared code for the regression scripts (sla_regression.py, isotope_regression.py).

Fits ordinary least-squares regressions  y = a + b * x  separately for limed (L)
and unlimed (U) subplots of every fertilizer treatment, draws one plot per
treatment and writes the statistics to CSV.

Plot style:
    - solid regression line  : p <= ALPHA
    - dotted regression line : p >  ALPHA
    - legend shows R² and p, no background grid, confidence bands optional
"""

import math
import os
import re
import tomllib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # this file lives in <project>/src

# The (confidential) data is kept OUTSIDE the project folder, so it can never end up
# in git or be reached by tools that only have access to the project.
#
# Where the data is, in order of priority:
#   1. CSV paths given on the command line
#   2. config.toml in the project root  (copy config.example.toml to create it)
#   3. environment variable PHD_DATA_DIR
#   4. a folder "PHD Data" on the Desktop (also checks the OneDrive Desktop)
CONFIG_FILE = PROJECT_ROOT / "config.toml"
DATA_FOLDER_NAME = "PHD Data"


def load_config() -> dict:
    """Read config.toml from the project root ({} if it does not exist)."""
    if not CONFIG_FILE.is_file():
        return {}
    try:
        with open(CONFIG_FILE, "rb") as f:
            return tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise SystemExit(
            f"Error in {CONFIG_FILE}: {e}\n"
            "Tip: write Windows paths in single quotes, e.g.  data_dir = 'C:\\Users\\me\\Desktop\\PHD Data'"
        )


def _path_or_none(value):
    return Path(value).expanduser() if isinstance(value, str) and value.strip() else None


def _default_data_dir() -> Path:
    env = os.environ.get("PHD_DATA_DIR")
    if env:
        return Path(env).expanduser()
    home = Path.home()
    candidates = [
        home / "Desktop" / DATA_FOLDER_NAME,
        home / "OneDrive" / "Desktop" / DATA_FOLDER_NAME,  # Desktop synced by OneDrive
    ]
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


CONFIG = load_config()
_paths = CONFIG.get("paths", {})
DATA_DIR = _path_or_none(_paths.get("data_dir")) or _default_data_dir()
# results contain the data points -> by default they stay with the data
RESULTS_DIR = _path_or_none(_paths.get("results_dir")) or DATA_DIR / "results"


LIME_LABELS = {"L": "Limed", "U": "Unlimed"}
LIME_COLORS = {"L": "#1f77b4", "U": "#d62728"}
LIME_MARKERS = {"L": "o", "U": "s"}
CI_LEVEL = 0.95  # confidence band around regression lines (only if show_ci=True)
ALPHA = 0.05     # p > ALPHA -> regression line drawn dotted
PCT_LABEL_ALPHA = 0.6  # transparency of the % change labels (1 = opaque)

# Sizes – tuned so that 7 plots side by side on one 16:9 slide stay readable
FIG_SIZE = (6.4, 5.4)      # inches, single-treatment plots
TITLE_SIZE = 17
TITLE_WRAP = 26            # titles longer than this go onto two lines
AXIS_LABEL_SIZE = 17
TICK_SIZE = 15
LEGEND_SIZE = 13
PCT_LABEL_SIZE = 18
MARKER_SIZE = 70           # scatter point area (pt²)
LINE_WIDTH = 3
LEGEND_HEADROOM = 0.30     # extra space above the data (share of data range) for the legend
NA_VALUES = ["NA", "na", "N/A", "NaN", ""]


# ----------------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------------
def read_csv_by_position(path: Path, columns: list[str], numeric: list[str]) -> pd.DataFrame:
    """
    Read a CSV and rename its columns by POSITION to `columns`.
    The file must have exactly len(columns) columns, which keeps different
    data formats in the same folder from being mixed up.
    Raises ValueError if the column count does not match.
    """
    df = pd.read_csv(path, na_values=NA_VALUES, sep=None, engine="python")
    df = df.dropna(axis=1, how="all")  # ignore empty trailing columns (e.g. trailing commas)
    if df.shape[1] != len(columns):
        raise ValueError(f"{path.name} has {df.shape[1]} columns, expected {len(columns)}.")
    df.attrs["original_names"] = list(df.columns)
    df.columns = columns

    df["treatment"] = df["treatment"].astype(str).str.strip()
    df["lime"] = df["lime"].astype(str).str.strip().str.upper()
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def configured_files(config_key: str) -> list[Path]:
    """
    Files listed under [files] <config_key> in config.toml.
    Relative entries (e.g. just a file name) are taken relative to DATA_DIR.
    """
    entries = CONFIG.get("files", {}).get(config_key, [])
    if isinstance(entries, str):
        entries = [entries]
    files = []
    for e in entries:
        p = _path_or_none(e)
        if p is None:
            continue
        files.append(p if p.is_absolute() else DATA_DIR / p)
    return files


def find_csv_files(paths, columns, numeric, config_key=None):
    """
    Return [(path, dataframe)] for the input files:
      - paths given on the command line, else
      - the files listed in config.toml under [files] <config_key>, else
      - every CSV directly in DATA_DIR with the right number of columns
        (other files are skipped with a message).
    """
    explicit = list(paths) or (configured_files(config_key) if config_key else [])
    if explicit:
        missing = [str(p) for p in explicit if not Path(p).is_file()]
        if missing:
            raise SystemExit("File(s) not found:\n  " + "\n  ".join(missing))
        return [(Path(p), read_csv_by_position(Path(p), columns, numeric)) for p in explicit]

    if not DATA_DIR.is_dir():
        raise SystemExit(f"Data folder not found: {DATA_DIR}\n"
                         f"Set data_dir in {CONFIG_FILE.name} (see config.example.toml), "
                         f"or pass the CSV path as an argument.")
    # only the top level of the data folder (results/ below it holds output CSVs)
    loaded = []
    for p in sorted(DATA_DIR.glob("*.csv")):
        try:
            loaded.append((p, read_csv_by_position(p, columns, numeric)))
        except ValueError as e:
            print(f"Skipping {p.name}: {e}")
    return loaded


# ----------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------
def fit_regression(x: np.ndarray, y: np.ndarray) -> dict:
    """Ordinary least-squares fit y = a + b*x with summary statistics."""
    n = len(x)
    if n < 3 or np.ptp(x) == 0:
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


def compare_lime(sub: pd.DataFrame, x: str, y: str) -> dict:
    """
    ANCOVA-style test within one treatment:  y ~ x * lime
    - interaction term (x:lime)   -> do limed/unlimed SLOPES differ?
    - lime term in additive model -> do limed/unlimed LEVELS differ (same slope)?
    """
    sub = sub.dropna(subset=[x, y])
    if sub["lime"].nunique() < 2 or len(sub) < 6:
        return {}
    full = smf.ols(f"{y} ~ {x} * C(lime)", data=sub).fit()
    additive = smf.ols(f"{y} ~ {x} + C(lime)", data=sub).fit()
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


def fitted_change(r: dict, x_start: float, x_end: float) -> dict:
    """Value of the regression line at the first and last x, and the % change between them."""
    y_start = r["intercept"] + r["slope"] * x_start
    y_end = r["intercept"] + r["slope"] * x_end
    pct = (y_end - y_start) / abs(y_start) * 100 if y_start != 0 else np.nan
    return {"fit_start": y_start, "fit_end": y_end, "pct_change": pct}


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


# ----------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------
def pretty_treatment(name: str) -> str:
    return name.replace("_", " ")


def safe_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def plot_treatment(ax, sub, treatment, x, y, x_label, y_label, show_ci=False,
                   show_pct=False, y_lim=None):
    d_all = sub.dropna(subset=[x, y])
    if d_all.empty:
        ax.set_title(pretty_treatment(treatment) + " (no data)")
        return
    x_grid = np.linspace(d_all[x].min(), d_all[x].max(), 200)
    legend_lines = []
    pct_labels = []  # (y position, text, color)
    if y_lim is not None:
        ax.set_ylim(y_lim)

    for lime in sorted(sub["lime"].unique()):
        d = d_all[d_all["lime"] == lime]
        color = LIME_COLORS.get(lime)
        label = LIME_LABELS.get(lime, lime)
        ax.scatter(d[x], d[y], color=color, marker=LIME_MARKERS.get(lime, "o"),
                   s=MARKER_SIZE, alpha=0.75, edgecolor="white", linewidth=0.7, zorder=3)
        r = fit_regression(d[x].values, d[y].values)
        if "slope" not in r:
            continue
        fit, lo, hi = confidence_band(d[x].values, d[y].values, x_grid)
        significant = r["p_value"] <= ALPHA
        line, = ax.plot(x_grid, fit, color=color, linewidth=LINE_WIDTH, zorder=4,
                        linestyle="-" if significant else ":")
        if show_ci:
            ax.fill_between(x_grid, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
        # legend entry shows line style AND point marker
        legend_lines.append(Line2D(
            [0], [0], color=color, linewidth=LINE_WIDTH, linestyle=line.get_linestyle(),
            marker=LIME_MARKERS.get(lime, "o"), markersize=10, alpha=1,
            markerfacecolor=color, markeredgecolor="white", markeredgewidth=0.5,
            label=f"{label}: R² = {r['r_squared']:.2f}, {p_text(r['p_value'])}"))
        if show_pct:
            ch = fitted_change(r, x_grid[0], x_grid[-1])
            pct_labels.append([ch["fit_end"], f"{ch['pct_change']:+.0f} %", color])

    if pct_labels:
        _draw_pct_labels(ax, pct_labels, x_grid[-1])

    title = pretty_treatment(treatment)
    plots = sub["plot"].dropna().unique()
    if len(plots):
        plot_txt = f"(Plot {', '.join(map(str, plots))})"
        title += ("\n" if len(title) > TITLE_WRAP else "  ") + plot_txt
    ax.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=AXIS_LABEL_SIZE, fontweight="bold")
    ax.set_ylabel(y_label, fontsize=AXIS_LABEL_SIZE, fontweight="bold")
    ax.tick_params(labelsize=TICK_SIZE, width=1.2, length=5)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    if legend_lines:
        ax.legend(handles=legend_lines, fontsize=LEGEND_SIZE, loc="upper right", frameon=True,
                  framealpha=0.85, handlelength=2.5, borderpad=0.4, labelspacing=0.3)


def _draw_pct_labels(ax, labels, x_end):
    """
    Write the % change inside the plot frame at the right end of each regression
    line, in the line's color. The lowest line gets its label below the line,
    all others above it, so two labels never sit on top of each other.
    """
    y0, y1 = ax.get_ylim()
    labels.sort(key=lambda l: l[0])
    for i, (y_pos, text, color) in enumerate(labels):
        below = (i == 0 and len(labels) > 1)
        # keep the label inside the frame near the top / bottom edge
        if not below and y_pos > y1 - 0.08 * (y1 - y0):
            below = True
        elif below and y_pos < y0 + 0.08 * (y1 - y0):
            below = False
        ax.annotate(text, xy=(x_end, y_pos), xytext=(0, -9 if below else 9),
                    textcoords="offset points", color=color, fontsize=PCT_LABEL_SIZE,
                    fontweight="bold", ha="right", va="top" if below else "bottom",
                    alpha=PCT_LABEL_ALPHA,
                    zorder=2.5)  # below the data points (zorder 3): points stay visible


# ----------------------------------------------------------------------------
# Analysis of one y-variable
# ----------------------------------------------------------------------------
def analyse_variable(df, x, y, x_label, y_label, out_dir: Path, title,
                     show_ci=False, dpi=200, show_pct=False):
    """
    Regress y on x for every treatment × lime, write plots and CSVs to out_dir.

    out_dir/plot_<treatment>.png, all_treatments.png,
    regression_results.csv, lime_comparison.csv

    show_pct: write the total % change of each regression line (first to last
              x value) at the right edge of the plot, and add it to the CSV.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    treatments = list(dict.fromkeys(df["treatment"]))  # keep file order
    reg_rows, cmp_rows = [], []

    # Shared y-limits so treatments can be compared visually
    y_vals = df[y].dropna()
    y_range = (y_vals.max() - y_vals.min()) or 1
    y_lim = (y_vals.min() - 0.05 * y_range, y_vals.max() + LEGEND_HEADROOM * y_range)

    n = len(treatments)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig_all, axes = plt.subplots(nrows, ncols, figsize=(FIG_SIZE[0] * ncols, FIG_SIZE[1] * nrows), squeeze=False)

    for i, treatment in enumerate(treatments):
        sub = df[df["treatment"] == treatment]

        for lime in sorted(sub["lime"].unique()):
            d = sub[sub["lime"] == lime].dropna(subset=[x, y])
            r = fit_regression(d[x].values, d[y].values)
            if show_pct and "slope" in r:
                # same x range as the drawn line (whole treatment, both lime levels)
                x_all = sub.dropna(subset=[x, y])[x]
                r.update(fitted_change(r, x_all.min(), x_all.max()))
            reg_rows.append({"treatment": treatment,
                             "plot": ", ".join(map(str, sub["plot"].unique())),
                             "lime": lime, **r})

        comparison = compare_lime(sub, x, y)
        if comparison:
            cmp_rows.append({"treatment": treatment, **comparison})

        fig, ax = plt.subplots(figsize=FIG_SIZE)
        plot_treatment(ax, sub, treatment, x, y, x_label, y_label, show_ci, show_pct, y_lim)
        fig.tight_layout()
        fig.savefig(out_dir / f"plot_{safe_filename(treatment)}.png", dpi=dpi)
        plt.close(fig)

        ax_g = axes[i // ncols][i % ncols]
        plot_treatment(ax_g, sub, treatment, x, y, x_label, y_label, show_ci, show_pct, y_lim)

    for j in range(n, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")
    fig_all.suptitle(title, fontsize=TITLE_SIZE + 4, fontweight="bold")
    fig_all.tight_layout(rect=[0, 0, 1, 0.97])
    fig_all.savefig(out_dir / "all_treatments.png", dpi=dpi)
    plt.close(fig_all)

    reg_df = pd.DataFrame(reg_rows)
    cmp_df = pd.DataFrame(cmp_rows)
    reg_df.to_csv(out_dir / "regression_results.csv", index=False)
    cmp_df.to_csv(out_dir / "lime_comparison.csv", index=False)

    with pd.option_context("display.width", 160, "display.max_columns", 20,
                           "display.float_format", "{:.4f}".format):
        print(f"\n{title}")
        cols = [c for c in ["treatment", "lime", "n", "slope", "slope_se", "r_squared", "p_value"]
                if c in reg_df]
        print(reg_df[cols].to_string(index=False))
    return reg_df, cmp_df


def add_common_args(parser):
    parser.add_argument("csv", nargs="*", type=Path,
                        help="input CSV file(s) (default: files from config.toml, "
                             f"else every matching .csv in {DATA_DIR})")
    parser.add_argument("-o", "--out", type=Path, default=RESULTS_DIR,
                        help=f"output folder (default: {RESULTS_DIR})")
    parser.add_argument("--ci", action="store_true", help="show 95%% confidence bands")
    parser.add_argument("--dpi", type=int, default=200, help="image resolution (default 200)")
