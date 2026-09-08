# ☀️ Solar Power Forecasting with Calibrated Uncertainty Estimates

> Most tutorials predict a single "expected output" number for solar power. This project goes one step further: it also asks **how confident should we be in that number**, and checks — honestly, with real held-out data — whether that confidence is actually justified.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

- [Problem statement](#problem-statement)
- [Results](#results)
- [Demo](#demo)
- [Tech stack](#tech-stack)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Methodology](#methodology)
- [What I'd add with more time](#what-id-add-with-more-time)
- [Development timeline](#development-timeline)
- [License](#license)

---

## Problem statement

Grid operators and plant owners don't just want to know *how much* solar power a plant will produce in the next hour — they need to know *how sure* to be about that number, because that determines how much backup/reserve capacity to keep available. A point forecast that's off by 5% on a clear day and off by 30% on a cloudy day is a very different (and more useful) piece of information than a single blended "average error" statistic.

This project builds:
1. A **point forecast model** (LightGBM) predicting short-horizon AC power output from weather-sensor readings and time features.
2. A **quantile regression layer** on top of it, producing a full prediction interval (not just one number) for every forecast.
3. A **calibration check** — do the 90% intervals actually contain the true value 90% of the time on held-out data?
4. An **error breakdown by weather condition** (clear vs. cloudy), because aggregate accuracy hides exactly the failure mode that matters operationally.
5. A small **interactive Streamlit demo** to explore forecasts and intervals over the test period.

## Results

> **Note:** the table below is the results template this README ships with. Replace the bracketed placeholders with your own numbers after running `src/train_point_model.py` and `src/train_quantile_model.py` on your train/test split — don't reuse these placeholders as if they were real results.

**Point forecast vs. baselines** (MAE reported as % of the plant's maximum observed AC output in the training period)

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Persistence (naive, last observed value) | `[X]%` | `[X]%` | `[X]` |
| Linear regression | `[X]%` | `[X]%` | `[X]` |
| **LightGBM (tuned)** | `[X]%` | `[X]%` | `[X]` |

**Calibration of the 90% prediction interval** (quantile regression, 5th–95th percentile)

| Nominal coverage | Empirical coverage on test set | Mean interval width |
|---|---|---|
| 90% | `[X]%` | `[X]%` |

**Error by weather condition**

| Condition (by irradiation) | MAE | Notes |
|---|---|---|
| Clear / high irradiation | `[X]%` | Easiest regime |
| Cloudy / variable irradiation | `[X]%` | `[N]x` higher error than clear days |

Once filled in, this section is your CV evidence: *"Built a solar power forecasting model with quantile-regression uncertainty estimates; achieved [X]% MAE, [Y]% empirical coverage on 90% intervals, and identified [N]x higher error on cloudy vs. clear days."*

## Demo

`app/dashboard.py` (Streamlit) lets you pick a date range from the test period and see: the actual power output, the point forecast, and the shaded 90% prediction interval, plus a small panel showing whether that day was correctly "inside" its own interval.

## Tech stack

- **Language:** Python 3.10+
- **Data handling:** `pandas`, `numpy`
- **Modeling:** `lightgbm` (point forecast **and** quantile/pinball-loss regression for uncertainty), `scikit-learn` (baseline linear regression, `RandomizedSearchCV` for hyperparameter tuning, train/test splitting)
- **Explainability:** `shap` (feature importance for the LightGBM point-forecast model)
- **Evaluation:** custom calibration code (empirical coverage, reliability plot) in `src/evaluation.py`
- **Visualization:** `matplotlib`, `seaborn`
- **Demo/deployment:** `streamlit`
- **Testing:** `pytest`
- **Config:** a single `config.yaml`, no secrets or API keys required — the dataset is a static public download

This project deliberately does **not** use any external paid API (no LLM calls, no live weather API) — every step runs offline once the dataset is downloaded, which keeps it fully reproducible for anyone reviewing your CV/GitHub.

## Repository structure

```
solar-power-forecast/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── config.yaml                        # paths, model hyperparameters, quantile list
├── Makefile                           # convenience commands (make data / train / test / dashboard)
├── data/
│   ├── raw/                           # place the downloaded Kaggle CSVs here (gitignored)
│   └── processed/                     # merged, cleaned modeling table (gitignored)
├── notebooks/
│   ├── 01_eda.ipynb                          # daily/seasonal patterns, irradiation vs. power, missingness
│   ├── 02_feature_engineering.ipynb          # lags, rolling stats, time-of-day features
│   ├── 03_baseline_and_point_forecast.ipynb  # persistence + linear regression + LightGBM + SHAP
│   ├── 04_quantile_regression.ipynb          # pinball-loss quantile models, prediction intervals
│   └── 05_calibration_and_error_analysis.ipynb   # empirical coverage, clear vs. cloudy error breakdown
├── src/
│   ├── __init__.py
│   ├── utils.py                       # config loading, logging setup, shared paths
│   ├── data_loader.py                 # loads + merges the Kaggle generation & weather CSVs
│   ├── features.py                    # lag features, rolling stats, time features
│   ├── baselines.py                   # persistence + linear regression baselines
│   ├── train_point_model.py           # LightGBM point forecast + RandomizedSearchCV + SHAP
│   ├── train_quantile_model.py        # LightGBM quantile/pinball-loss models
│   └── evaluation.py                  # MAE/RMSE/R², empirical coverage, clear-vs-cloudy breakdown
├── app/
│   └── dashboard.py                   # Streamlit demo
├── tests/
│   ├── test_features.py
│   └── test_evaluation.py
├── models/                            # saved trained models (gitignored)
└── reports/
    └── figures/                       # exported calibration + error plots
```

> **Build status note:** this repo is scaffolded per the structure above. `config.yaml`, `src/utils.py`, and `src/data_loader.py` (data loading/merging) are implemented first, since every later step depends on having a clean modeling table. Feature engineering, modeling, evaluation, and the dashboard follow the week-by-week plan below and currently exist as placeholder stubs until their scheduled week.

## Getting started

```bash
# 1. Clone and enter the repo
git clone https://github.com/<your-username>/solar-power-forecast.git
cd solar-power-forecast

# 2. Set up environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Get the data
# Download "Solar Power Generation Data" from Kaggle:
# https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
# and place the 4 CSVs (Plant_1_Generation_Data.csv, Plant_1_Weather_Sensor_Data.csv,
# Plant_2_Generation_Data.csv, Plant_2_Weather_Sensor_Data.csv) into data/raw/

# 4. Build the modeling table
python -m src.data_loader

# 5. Run feature engineering, training, and evaluation (as each is implemented)
python -m src.features
python -m src.train_point_model
python -m src.train_quantile_model
python -m src.evaluation

# 6. Explore the demo
streamlit run app/dashboard.py
```

## Methodology

**Data.** [Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data) — 34 days of 15-minute-interval generation data from 22 inverters across two solar plants, paired with plant-level weather-sensor readings (ambient temperature, module temperature, irradiation). `src/data_loader.py` sums inverter-level `AC_POWER` to a single plant-level output series and merges it with the weather sensor readings on timestamp.

**Features.** Lagged power output (previous timestep, previous hour), rolling means of irradiation and temperature, and time-of-day/time-of-year features (hour, day of year, encoded cyclically). Irradiation is the single strongest predictor of output and is also used directly to define the "clear vs. cloudy" split used in the error-by-condition analysis.

**Point forecast.** LightGBM regression, tuned with `RandomizedSearchCV` over a small hyperparameter grid (number of leaves, learning rate, min data in leaf), evaluated with a **time-based** train/test split (never shuffled — the test period is strictly after the training period, matching how the model would actually be used). SHAP values are used to check that the model is relying on physically sensible features (irradiation, hour of day) rather than spurious ones.

**Uncertainty via quantile regression.** A second set of LightGBM models is trained with the pinball/quantile loss (`objective="quantile"`), one model per quantile (5th, 50th, 95th at minimum — 10th/25th/75th/90th optionally, if time allows). The 5th and 95th percentile outputs together form a 90% prediction interval for every forecast.

**Calibration.** The core check this project insists on: count, on the held-out test set, what fraction of actual outcomes fall inside the predicted 90% interval. If it's close to 90%, the model's uncertainty estimate is trustworthy; if it's far off (e.g. 70% or 99%), the interval is over- or under-confident, and that's reported honestly rather than hidden.

**Error by weather condition.** Test-set days are split into clear vs. cloudy/variable buckets using the irradiation column, and MAE is computed separately for each — because a single blended accuracy number hides exactly the operational failure mode (cloudy-day unpredictability) that motivates the whole project.

## What I'd add with more time

- Multi-plant generalization (train on Plant 1, test on Plant 2) to check whether the model transfers across sites.
- A learned weather-regime classifier instead of a simple irradiation threshold for the clear/cloudy split.
- Comparing quantile regression against a second uncertainty method (e.g. a small bootstrap ensemble) to see if they agree.
- Deploying the Streamlit demo publicly (Streamlit Community Cloud) for a shareable CV link.

## Development timeline

| Week | Focus |
|---|---|
| 1 | Get the dataset, build the merged modeling table, EDA |
| 2 | Feature engineering (lags, rolling stats, time features), baseline models |
| 3 | LightGBM point forecast, `RandomizedSearchCV` tuning, SHAP |
| 4 | Quantile regression — build 90% prediction intervals |
| 5 | Calibration check (empirical coverage) + weather-condition error breakdown |
| 6 | Streamlit dashboard, `pytest` tests, README/results polish |
| 7 *(buffer)* | Deploy demo, clean up repo, finalize CV bullet with real numbers |

## License

MIT — see [LICENSE](LICENSE).

---

*Portfolio project demonstrating applied ML for energy forecasting: point prediction, honest uncertainty quantification via quantile regression, and calibration validation — scoped to be fully explainable end-to-end in an interview.*
