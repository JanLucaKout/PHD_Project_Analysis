# Leaf Trait Analysis
Tools for analysing leaf data: measuring leaf area from images, and regression analyses of leaf traits against atmospheric CO₂.

## Setup
```
pip install -r requirements.txt
```

## Data location and configuration
The data is confidential and is kept **outside** this project. Results are written next to the data by default, because the plots and tables contain the data points.

Paths are set in **`config.toml`** in the project root:
1. Copy `config.example.toml` to `config.toml` (it is ignored by git, so your paths stay private).
2. Fill in `data_dir` (folder with the CSV files) and optionally `results_dir`.
3. Optionally list exactly which files each script should analyse (`sla_files`, `isotope_files`); file names alone are looked up in `data_dir`.

Write Windows paths in single quotes, e.g. `data_dir = 'C:\Users\me\Desktop\PHD Data'`.
Without a config the scripts use a folder `PHD Data` on the Desktop. CSV paths and `-o <folder>` given on the command line override the config.

If no file list is set, both regression scripts pick only the CSV files in `data_dir` with their own column layout (6 or 10 columns), so both kinds of file can sit side by side. Shared code lives in `src/regression_core.py`.

## 1. Leaf area by background exclusion (`src/leaf_area_calculation.py`)
Calculate the desired area in images by filtering out the Background using HSV-Values.

In an interactable GUI you can select the following:
- Input Folder: The folder containing images in the .jpg, .jpeg or .tif format.
- Output Folder: The folder for the resulting .csv file and overlay images.
- Background Hue Range: 0-179 (Default: 0-179)
- Background Saturation Range: 0-255 (Default: 0-40)
- Background Value Range: 0-255 (Default: 70-255)
- Overlay Image Color (RGB): 0-255, 0-255, 0-255 (Default: 255, 0, 255 - Magenta)
- Calculate Area: Starts the area calculation

## 2. SLA vs. CO₂ regression (`src/sla_regression.py`)
Fits linear regressions of SLA against atmospheric CO₂, one plot per fertilizer treatment, comparing limed and unlimed subplots.

Input CSV columns (by position, header names may differ):

| Column | Content |
|---|---|
| A | Year |
| B | Plot label |
| C | Fertilizer treatment |
| D | Lime status (`L` = limed, `U` = unlimed) |
| E | Atmospheric CO₂ (x-axis) |
| F | SLA in cm²/g (y-axis) |

Missing values may be `NA` or empty.

Run:
```
python src/sla_regression.py              # files from config.toml
python src/sla_regression.py my.csv       # specific file(s)
python src/sla_regression.py my.csv -o out --ci --dpi 300   # --ci adds 95 % confidence bands
```

Output in `<results_dir>/<csv name>/`:
- `plot_<treatment>.png` – one figure per treatment, limed vs. unlimed; solid line = p ≤ 0.05, dotted line = p > 0.05
- `all_treatments.png` – all treatments in one grid
- `regression_results.csv` – slope (± SE, 95 % CI), intercept, R², p, n per treatment × lime
- `lime_comparison.csv` – ANCOVA (`sla ~ co2 * lime`): do limed/unlimed slopes or levels differ?

## 3. δ¹³C and iWUE vs. CO₂ regression (`src/isotope_regression.py`)
Same plot style as above, with two analyses per fertilizer treatment:
δ¹³C of plant matter vs. CO₂, and intrinsic water-use efficiency (iWUE) vs. CO₂.

Input CSV columns (by position, header names may differ):

| Column | Content |
|---|---|
| A | Year |
| B | Plot label |
| C | Fertilizer treatment |
| D | Lime status (`L` = limed, `U` = unlimed) |
| E | Atmospheric CO₂ in ppm (x-axis) |
| F | δ¹³C of atmospheric CO₂ in ‰ |
| G | Foliar nitrogen in mg |
| H | SLA in cm²/g |
| I | δ¹³C of plant matter in ‰ (y-axis, analysis 1) |
| J | iWUE in µmol/mol (y-axis, analysis 2) |

Run:
```
python src/isotope_regression.py            # files from config.toml
python src/isotope_regression.py my.csv     # specific file(s)
```

Output in `<results_dir>/<csv name>/d13C_plant/` and `.../iWUE/`, each with the same files as above.
All regression plots show the total % change of each regression line (from the first to the last CO₂ value) at its right end, in the line's color and semi-transparent; the values are in `regression_results.csv` (`fit_start`, `fit_end`, `pct_change`). For δ¹³C (negative values) the % refers to the absolute value: a positive % means the value increased, i.e. became less negative.
To switch the % labels on or off for an analysis, change the last value of its line in `ANALYSES`.
To plot another column against CO₂ (e.g. foliar N or δ¹³C of atmospheric CO₂), add a line to `ANALYSES` in the script.

## 4. Make a shareable fake copy of a data file (`src/garble_csv.py`)
Creates a CSV with the **same structure** as a real data file but **no real measurements**, e.g. to develop or debug the scripts with someone who must not see the data.

```
python src/garble_csv.py "C:\...\PHD Data\isotopes.csv"     # -> isotopes_garbled.csv next to the input
python src/garble_csv.py input.csv -o fake.csv
python src/garble_csv.py input.csv --anonymize-labels         # also replace treatment names by Group_A, Group_B ...
python src/garble_csv.py input.csv --no-range                 # fake values not even in the real value range
python src/garble_csv.py input.csv --keep E --garble Plot     # override which columns are kept (name or letter)
```

- **Kept:** header, column order, rows, text columns (treatment, lime) and whole-number columns (year, plot).
- **Replaced:** every other numeric column, with newly generated random values: a random trend over the years plus noise, per plot and lime level. Columns with one value per year (atmospheric CO₂, atmospheric δ¹³C) get one random value per year. The number of missing values is kept, their positions are random.
- Only a blurred, rounded value range per column is taken from the real data (none with `--no-range`). The random generator is seeded freshly every run and the seed is not stored, so the original values cannot be recovered.
- The script prints which columns were kept and which were replaced. **Always check that list and the output file before sharing it.**

## 5. Leaf N per area, Vcmax and Jmax (`src/leaf_photosynthesis.py`)
Calculates Na, Vcmax and Jmax for every row of the isotope data files (same 10-column layout and `isotope_files` config entry as section 3; used columns: E = CO₂, G = foliar N, H = SLA) and plots each against atmospheric CO₂, limed vs. unlimed per fertilizer treatment.

| Variable | Formula | Unit |
|---|---|---|
| Na | Foliar N / SLA | g N m⁻² |
| Vcmax | 50 × Na × e^(−0.0009 × (Ca − 280)) | µmol m⁻² s⁻¹ |
| Jmax | 1.8 × Vcmax | µmol m⁻² s⁻¹ |

SLA is converted from cm² g⁻¹ to m² g⁻¹. The unit of the foliar N column is set with `N_UNIT` at the top of the script (`fraction` = g N g⁻¹, default; `percent`; `mg_per_g`); a warning appears if Na looks implausible. The constants (50, 0.0009, 280, 1.8) are also settings at the top of the script.

```
python src/leaf_photosynthesis.py           # files from config.toml
python src/leaf_photosynthesis.py my.csv
```

Output in `<results_dir>/<csv name>/`: `leaf_traits.csv` (input + Na, Vcmax, Jmax) and regression plots/tables vs. CO₂ in `Na/`, `Vcmax/`, `Jmax/`.
