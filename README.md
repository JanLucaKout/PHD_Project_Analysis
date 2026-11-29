# Leaf Trait Analysis
Tools for analysing leaf data: measuring leaf area from images, and regression analyses of leaf traits against atmospheric CO₂.

## Setup
```
pip install -r requirements.txt
```

## Data location and configuration
The data is confidential and is kept **outside** this project. Results are written next to the data by default, because the plots and tables contain the data points.

Input files and output folders are set **per script** in **`config.toml`** in the project root:
1. Copy `config.example.toml` to `config.toml` (it is ignored by git, so your paths stay private).
2. Fill in the `input` file and `output_dir` folder of each script:

| Section in `config.toml` | Script | Input | Output |
|---|---|---|---|
| `[sla_regression]` | `sla_regression.py` | SLA data (6 columns) | `output_dir` folder |
| `[isotope_regression]` | `isotope_regression.py` | isotope data (10 columns) | `output_dir` folder |
| `[leaf_photosynthesis_calc]` | `leaf_photosynthesis_calc.py` | isotope data (10 columns) | `output` **file** (13 columns: input + Na, Vcmax, Jmax) |
| `[leaf_photosynthesis_regression]` | `leaf_photosynthesis_regression.py` | the CSV from `leaf_photosynthesis_calc.py` (13 columns) | `output_dir` folder |

Write Windows paths in single quotes, e.g. `input = 'C:\Users\me\Desktop\PHD Data\SLA.csv'`.
Full paths are easiest. Short forms work too: a file given by name only is looked up in `data_dir`, a folder given by name only is created inside `results_dir` (both set under `[paths]`). CSV paths and `-o` given on the command line override the config.

**Faulty data points:** write `N/A` (or `NA`, or leave the cell empty) instead of the value. These points are left out of the calculations and regressions. CSV files saved by a German Excel (`;` separator, decimal comma) are read correctly too.

Shared code lives in `src/regression_core.py`.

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

Faulty values: `N/A`.

Run:
```
python src/sla_regression.py              # input / output_dir from config.toml
python src/sla_regression.py my.csv -o out --ci --dpi 300   # override config; --ci adds 95 % confidence bands
```

Output in `output_dir`:
- `plot_<treatment>.png` – one figure per treatment, limed vs. unlimed; solid line = p ≤ 0.05, dotted line = p > 0.05
- `all_treatments.png` – all treatments in one grid
- `regression_results.csv` – per treatment × lime: slope (± SE, 95 % CI), intercept, R², p, n, and the total change of the regression line from the lowest to the highest CO₂ value: `fit_start`, `fit_end` and `percent_change` (in %)
- `lime_comparison.csv` – ANCOVA (`sla ~ co2 * lime`): do limed/unlimed slopes or levels differ?

## 3. δ¹³C and iWUE vs. CO₂ regression (`src/isotope_regression.py`)
Same plot style as above, with two analyses per fertilizer treatment:
δ¹³C of plant matter vs. CO₂, intrinsic water-use efficiency (iWUE) vs. CO₂, and foliar nitrogen vs. CO₂.

Input CSV columns (by position, header names may differ):

| Column | Content |
|---|---|
| A | Year |
| B | Plot label |
| C | Fertilizer treatment |
| D | Lime status (`L` = limed, `U` = unlimed) |
| E | Atmospheric CO₂ in ppm (x-axis) |
| F | δ¹³C of atmospheric CO₂ in ‰ |
| G | Foliar nitrogen in mg (y-axis, analysis 3) |
| H | SLA in cm²/g |
| I | δ¹³C of plant matter in ‰ (y-axis, analysis 1) |
| J | iWUE in µmol/mol (y-axis, analysis 2) |

Run:
```
python src/isotope_regression.py            # input / output_dir from config.toml
```

Output in `output_dir/d13C_plant/`, `output_dir/iWUE/` and `output_dir/Foliar_N/`, each with the same files as above.
For δ¹³C (negative values) `percent_change` refers to the size of the value: −9 % means the value became more negative.
To plot another column against CO₂ (e.g. SLA or δ¹³C of atmospheric CO₂), add a line to `ANALYSES` in the script.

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

## 5. Leaf N per area, Vcmax and Jmax (two steps)
### Step 1 – calculate (`src/leaf_photosynthesis_calc.py`)
Calculates Na, Vcmax and Jmax for every row of the isotope data (10 columns as in section 3; used: E = CO₂, G = foliar N, H = SLA) and saves them in a CSV file.

| Variable | Formula | Unit |
|---|---|---|
| Na | Foliar N / SLA | g N m⁻² |
| Vcmax | 50 × Na × e^(−0.0009 × (Ca − 280)) | µmol m⁻² s⁻¹ |
| Jmax | 1.8 × Vcmax | µmol m⁻² s⁻¹ |

SLA is converted from cm² g⁻¹ to m² g⁻¹. The unit of the foliar N column is set with `N_UNIT` at the top of the script (`fraction` = g N g⁻¹, default; `percent`; `mg_per_g`); a warning appears if Na looks implausible. The constants (50, 0.0009, 280, 1.8) are also settings there. If foliar N, SLA or CO₂ of a row is N/A, its Na, Vcmax and Jmax are N/A.

Output CSV (13 columns): the 10 input columns unchanged, then `Na_(gN_m2)`, `Vcmax_(umol_m2_s)`, `Jmax_(umol_m2_s)` (columns K, L, M).
An existing output file is **not overwritten** (it may contain your manual edits); use `--overwrite` to replace it.

```
python src/leaf_photosynthesis_calc.py              # input / output from config.toml
python src/leaf_photosynthesis_calc.py --overwrite
```

### Check / edit the CSV
Open the CSV from step 1 and set faulty values to `N/A`. Each of Na, Vcmax and Jmax is used as it is in the file, so to remove a point from all three plots, set all three to `N/A`.

### Step 2 – regressions (`src/leaf_photosynthesis_regression.py`)
Plots Na, Vcmax and Jmax against atmospheric CO₂, limed vs. unlimed per fertilizer treatment, from the (edited) CSV of step 1. Can be run again any time after further edits.

```
python src/leaf_photosynthesis_regression.py        # input / output_dir from config.toml
```

Output in `output_dir/Na/`, `output_dir/Vcmax/` and `output_dir/Jmax/`, each with the same files as in section 2 (incl. `percent_change`).
