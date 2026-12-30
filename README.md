# Addis Ababa Road Traffic Accident (RTA) — Exploratory Data Analysis

Exploratory data analysis (EDA) and severity risk-factor study of **12,316 road traffic accidents** across **32 attributes** from the **Addis Ababa Road Traffic Accident (RTA) Dataset**.

> **Dataset Naming & Attribution Correction:** Earlier commits stored this file under the misnamed filenames `US_Accidents_Dec21_updated.csv` and `US_Accidents_Analysis.py`, and described it as a US traffic accidents dataset. Inspection of its schema (`Road_allignment`, `Area_accident_occured`, `Work_of_casuality`, `Fitness_of_casuality`), severity labels (`Slight Injury`, `Serious Injury`, `Fatal injury`), and known upstream string artifact (`statioNot a Pedestrianry vehicle`) confirms it is the **Addis Ababa Road Traffic Accident (RTA) Dataset** (commonly distributed on Kaggle as `RTA Dataset.csv`). Both the dataset and analysis script have been renamed (`RTA_Dataset.csv` and `rta_accidents_analysis.py`) to reflect the actual source data accurately.

---

## Key Verified Insights

| Dimension | Finding |
|---|---|
| **Dataset Size** | **12,316** records × **32** columns (0 duplicate rows; **16** columns contain missing values) |
| **Overall Severity** | Slight Injury: **10,415 (84.56%)** · Serious Injury: **1,743 (14.15%)** · Fatal injury: **158 (1.28%)** · Combined Serious + Fatal: **1,901 (15.44%)** |
| **Peak Hours** | Evening peak at **17:00–17:59** (**1,228**, 9.97%), followed by **18:00** (956), **16:00** (921), **15:00** (874), and morning peak at **08:00** (828). Lowest hour: **05:00** (76, 0.62%). |
| **Peak Day** | **Friday** has the highest volume (**2,041**, 16.57%); **Sunday** is lowest (**1,467**, 11.91%). |
| **Top Causes** | `No distancing` (**2,263**, 18.37%), `Changing lane to the right` (**1,808**, 14.68%), `Changing lane to the left` (**1,473**, 11.96%), `Driving carelessly` (**1,402**, 11.38%), `No priority to vehicle` (**1,207**, 9.80%). |
| **Top Collision Types** | `Vehicle with vehicle collision` (**8,774**, 71.24%), `Collision with roadside objects` (**1,786**, 14.50%), `Collision with pedestrians` (**896**, 7.28%), `Rollover` (**397**, 3.22%). |
| **Lighting Risk** | `Darkness - no lighting` shows a **28.12%** Serious/Fatal rate (54/192) and **2.60%** fatal rate — nearly **1.9×** the Serious/Fatal rate and **2.6×** the fatal rate of `Daylight` (14.88% S+F, 0.99% fatal). *(χ² = 45.02, dof = 6, p = 4.63 × 10⁻⁸)* |
| **Vehicles Involved** | Single-vehicle crashes (`1` vehicle) have a **28.16%** Serious/Fatal rate (562/1,996) vs **12.79%** for 2-vehicle crashes (1,067/8,340). *(χ² = 317.55, dof = 10, p = 3.01 × 10⁻⁶²; note sparse cells for 7 vehicles)* |
| **Road Surface & Weather** | Most crashes occur in `Dry` (**75.84%**) and `Normal` (**81.71%**) conditions; Serious/Fatal share is nearly identical on `Dry` (**15.56%**) vs `Wet or damp` (**15.29%**) roads *(χ² = 5.72, dof = 6, p = 0.455)*. |
| **Junction Types** | `Y Shape` (**4,543**, 36.89%), `No junction` (**3,837**, 31.15%), and `Crossing` (**2,177**, 17.68%) account for most crashes, with higher Serious/Fatal rates at `No junction` (**16.99%**) than `Crossing` (**11.81%**). *(χ² = 58.94, dof = 16, p = 7.88 × 10⁻⁷)* |

> **Statistical Note:** Exact chi-square p-values are computed when `scipy` is installed; tables with sparse categories (`min expected < 5`, such as `Flood over 3cm. deep`, `Fog or mist`, `X Shape`, or `7` vehicles) are explicitly flagged in console output and should be interpreted cautiously.

---

## Visualizations

All charts are generated programmatically by `rta_accidents_analysis.py` into `outputs/` at 200 DPI.

### 1. Temporal Patterns — Hour of Day & Day of Week
![Accidents by Hour of Day and Day of Week](outputs/accidents_by_time.png)

### 2. Environmental Conditions — Road Surface & Weather
![Accidents by Road Surface and Weather Conditions](outputs/environmental_conditions.png)

### 3. Collision Mechanics & Junction Configurations
![Accidents by Type of Collision and Types of Junction](outputs/collision_and_junction.png)

### 4. Accident Severity & Risk-Factor Breakdown
![Accident Severity and Risk-Factor Breakdown](outputs/severity_breakdown.png)

### 5. Leading Causes & Locations (Cleaned)
![Top 10 Causes of Accident and Top 10 Areas](outputs/top_causes_and_areas.png)

---

## Data Cleaning & Quality Notes

During loading, `rta_accidents_analysis.py` applies and logs the following deterministic cleaning steps:

1. **Find-and-replace artifact repair:** Fixed `'statioNot a Pedestrianry'` → `'stationary'` in `Pedestrian_movement` (**468 rows**, **481 substring occurrences**), caused by an upstream `"na"` → `"Not a Pedestrian"` replacement in the source dataset.
2. **Whitespace normalization:**
   - Trimmed leading/trailing whitespace in `Area_accident_occured` (**2,245 rows**), merging `'  Recreational areas'` (327) with `'Recreational areas'` (1) → **328** total.
   - Collapsed repeated internal whitespace in `Pedestrian_movement` (**131 rows**).
3. **Explicit timestamp parsing:** Parsed `Time` using `format='%H:%M:%S'` (**0 NaTs**, zero pandas inference warnings; single-digit hours such as `'1:06:00'` parse cleanly).
4. **Known upstream label retained as-is:** `'Rural village areasOffice areas'` (20 rows in `Area_accident_occured`) is kept untouched rather than guessed.

### Missing Values Summary (16 of 32 columns)

| Column | Missing Count | Missing % |
|---|---:|---:|
| `Defect_of_vehicle` | 4,427 | 35.95% |
| `Service_year_of_vehicle` | 3,928 | 31.89% |
| `Work_of_casuality` | 3,198 | 25.97% |
| `Fitness_of_casuality` | 2,635 | 21.39% |
| `Type_of_vehicle` | 950 | 7.71% |
| `Types_of_Junction` | 887 | 7.20% |
| `Driving_experience` | 829 | 6.73% |
| `Educational_level` | 741 | 6.02% |
| `Vehicle_driver_relation` | 579 | 4.70% |
| `Owner_of_vehicle` | 482 | 3.91% |
| `Lanes_or_Medians` | 385 | 3.13% |
| `Vehicle_movement` | 308 | 2.50% |
| `Area_accident_occured` | 239 | 1.94% |
| `Road_surface_type` | 172 | 1.40% |
| `Type_of_collision` | 155 | 1.26% |
| `Road_allignment` | 142 | 1.15% |

---

## Project Structure

```text
PRODIGY_DS_05/
├── RTA_Dataset.csv                  # Addis Ababa Road Traffic Accident dataset (12,316 × 32)
├── rta_accidents_analysis.py        # Cleaning, stats, chi-square tests, and chart generation
├── outputs/
│   ├── accidents_by_time.png
│   ├── environmental_conditions.png
│   ├── collision_and_junction.png
│   ├── severity_breakdown.png
│   └── top_causes_and_areas.png
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Optional: install scipy to display exact chi-square p-values
pip install scipy

# Run analysis and save all 5 charts to outputs/ (headless)
python rta_accidents_analysis.py

# Run analysis, save charts, and display them interactively
python rta_accidents_analysis.py --show
```

---

## License

This project is licensed under the [MIT License](LICENSE) — Copyright (c) 2025 Karthik Prasad M.
