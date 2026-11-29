# Leaf Trait Analysis
Tools for analysing leaf data: measuring leaf area from images, and regression analysis of specific leaf area (SLA) against atmospheric CO₂.

## Setup
```
pip install -r requirements.txt
```

## 1. Leaf area by background exclusion (`src/main.py`)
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
python src/sla_regression.py              # analyses every .csv in data/
python src/sla_regression.py my.csv       # specific file(s)
python src/sla_regression.py my.csv -o out --ci --dpi 300   # --ci adds 95 % confidence bands
```

Output in `results/<csv name>/`:
- `plot_<treatment>.png` – one figure per treatment, limed vs. unlimed; solid line = p ≤ 0.05, dotted line = p > 0.05
- `all_treatments.png` – all treatments in one grid
- `regression_results.csv` – slope (± SE, 95 % CI), intercept, R², p, n per treatment × lime
- `lime_comparison.csv` – ANCOVA (`sla ~ co2 * lime`): do limed/unlimed slopes or levels differ?
