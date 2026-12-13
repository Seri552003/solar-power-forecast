# ☀️ Solar Power Forecasting with Calibrated Uncertainty Estimates

> Most tutorials predict a single "expected output" number for solar power. This project goes one step further: it also asks **how confident should we be in that number**, and checks — honestly, on held-out data — whether that confidence is actually justified.

[![tests](https://github.com/seri552003/solar-power-forecast/actions/workflows/tests.yml/badge.svg)](https://github.com/seri552003/solar-power-forecast/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://solar-power-forecast-ld4crmsgwocmhysfaqu85s.streamlit.app/)

**🚀 Live dashboard: [solar-power-forecast-ld4crmsgwocmhysfaqu85s.streamlit.app](https://solar-power-forecast-ld4crmsgwocmhysfaqu85s.streamlit.app/)**

![1-hour-ahead forecast with 90% prediction interval on the held-out test week](reports/figures/forecast_vs_actual.png)

---

## Table of Contents

- [Problem statement](#problem-statement)
- [Headline results](#headline-results)
- [Results in detail](#results-in-detail)
- [Interactive dashboard](#interactive-dashboard)
- [Getting started](#getting-started)
- [Methodology](#methodology)
- [Repository structure](#repository-structure)
- [Tech stack](#tech-stack)
- [Limitations & what I'd add with more time](#limitations--what-id-add-with-more-time)
- [License](#license)

---

## Problem statement

Grid operators and plant owners don't just want to know *how much* solar power a plant will produce in the next hour — they need to know *how sure* to be about that number, because that determines how much reserve capacity to keep available. A forecast that's off by 5% on a clear day and 30% on a cloudy day is a very different (and more useful) piece of information than a single blended "average error".

This project builds, for **two solar plants** at **15-minute resolution**:

1. A **1-hour-ahead point forecast** (LightGBM, tuned with `RandomizedSearchCV`) of plant AC output from generation history, weather-sensor readings and time features — benchmarked against persistence, smart persistence and linear regression.
2. **SHAP** explanations to check the model relies on physically sensible drivers.
3. **Quantile regression** (LightGBM, pinball loss) producing 50% / 80% / 90% prediction intervals for every forecast.
4. A **calibration check** — do the 90% intervals contain the truth 90% of the time on held-out data? — plus a conformal (CQR) variant for comparison.
5. An **error breakdown by weather regime** (clear / partly cloudy / overcast).
6. An **interactive Streamlit dashboard** to explore forecasts, uncertainty bands, regime errors and trends.

## Headline results

Held-out test week: **11–17 June 2020**, both plants, daylight steps only (703 forecasts). All errors are **% of plant capacity**. Nothing from the test week was used for training, tuning or calibration.

| | |
|---|---|
| **Point forecast MAE** (LightGBM, 1 h ahead) | **9.1%** of capacity (4.8% incl. night hours) |
| **Improvement over persistence** | **36% lower MAE** (persistence: 14.2%) |
| **90% prediction interval, empirical coverage** | **89.5%** (Plant 1: 89.9%, Plant 2: 89.1%) |
| **Overcast vs. clear-sky error** | **1.5×** higher MAE under overcast skies |
| **Tuning** | `RandomizedSearchCV`, 40 candidates × 4 time-ordered folds: CV MAE 9.73% → 9.49% |

## Results in detail

### Point forecast vs. baselines

| Model | MAE | RMSE | R² | Skill vs persistence |
|---|---|---|---|---|
| Persistence (output in 1 h = output now) | 14.2% | 17.7% | 0.398 | — |
| Smart persistence (clear-sky-index persistence) | 10.6% | 14.9% | 0.574 | +25.3% |
| Linear regression (same features) | 9.1% | 12.7% | 0.688 | +35.5% |
| **LightGBM (tuned)** | **9.1%** | 12.8% | 0.684 | **+36.0%** |

Honest reading: both learned models beat the naive baselines by a wide margin, but on this small dataset (27 training days) **LightGBM and linear regression are statistically tied** — in time-series CV as well as on the test week. Most of the 1-hour-ahead signal is the clear-sky profile × current cloudiness, which is close to linear. LightGBM's advantage in this project is that the *same* model family gives well-calibrated **quantile** forecasts, and its errors are more regime-aware (see below).

### Explainability (SHAP)

![SHAP summary](reports/figures/shap_summary.png)

The top drivers are the clear-sky power/irradiation profile at the target time, smart persistence (current cloudiness projected forward), time of day, yesterday's output at the target time and current output/irradiation — exactly the physically expected ones. No spurious feature (e.g. plant ID) carries meaningful weight.

### Prediction-interval calibration

<img src="reports/figures/reliability_diagram.png" width="380" align="right" alt="Reliability diagram">

| Nominal | Quantile regression coverage | Mean width | Conformal (CQR) coverage | Mean width |
|---|---|---|---|---|
| **90%** | **89.5%** | 36.4% | 94.9% | 42.5% |
| 80% | 78.0% | 27.6% | 81.7% | 28.6% |
| 50% | 50.1% | 14.6% | 51.9% | 15.2% |

The raw LightGBM quantile intervals are well calibrated at every level (within 2 points of nominal). The conformal (CQR) correction, calibrated on the last 5 training days, *over*-covers: those calibration days were cloudier than the test week, so it widened the intervals more than needed. This is a useful lesson — conformal guarantees assume exchangeability, which weather time series don't strictly satisfy — so plain quantile regression is the primary method (switchable in `config.yaml`).

<br clear="right"/>

### Error by weather regime

<img src="reports/figures/error_by_regime.png" width="460" align="right" alt="Error by weather regime">

| Regime (clear-sky index at target time) | Share | Persistence MAE | LightGBM MAE | 90% coverage |
|---|---|---|---|---|
| Clear (kt ≥ 0.8) | 12% | 17.2% | **7.5%** | 86.3% |
| Partly cloudy | 69% | 15.3% | **10.0%** | 92.2% |
| Overcast (kt < 0.4) | 19% | 13.3% | **11.5%** | 78.3% |

- LightGBM error is **1.5× higher under overcast skies** than clear skies — the failure mode that aggregate metrics hide.
- Persistence shows the *opposite* pattern: its worst regime is clear skies, because on a clear day the morning/evening ramp makes "same as now" systematically wrong an hour later. LightGBM, which knows the clear-sky profile, cuts that error by 56%.
- Interval coverage drops to 78% under overcast conditions: the intervals are slightly over-confident exactly when the weather is worst — the obvious next thing to fix (see limitations).

<br clear="right"/>

## Interactive dashboard

**Try it live:** https://solar-power-forecast-ld4crmsgwocmhysfaqu85s.streamlit.app/

Or run it locally:

```bash
streamlit run app/dashboard.py
```

The dashboard reads the committed artefacts in `reports/`, so it runs without downloading data or retraining. Pick a plant, date range, interval level (50/80/90%) and interval method (quantile vs. conformal), then explore:

- **Forecast** — actual vs. LightGBM forecast with the shaded prediction band, optional baseline overlays, per-day summary table.
- **Uncertainty** — reliability diagram, coverage and interval width by hour of day.
- **Weather regimes** — MAE per model and coverage per regime.
- **Trends** — daily MAE trend, daily energy actual vs. forecast, rolling interval coverage.
- **Model & features** — SHAP importance, overall metrics, `RandomizedSearchCV` summary and best hyperparameters.

## Getting started

```bash
# 1. Clone and enter the repo
git clone https://github.com/seri552003/solar-power-forecast.git
cd solar-power-forecast

# 2. Set up the environment (Python 3.10+)
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Just look at the results — no data needed
streamlit run app/dashboard.py

# 4. Reproduce everything from scratch
#    Download "Solar Power Generation Data" from Kaggle:
#    https://www.kaggle.com/datasets/anikannal/solar-power-generation-data
#    and put the 4 CSVs (Plant_1_Generation_Data.csv, Plant_1_Weather_Sensor_Data.csv,
#    Plant_2_Generation_Data.csv, Plant_2_Weather_Sensor_Data.csv) in data/raw/
python -m src.pipeline          # or: make all   (~2 min on a laptop)

# 5. Run the tests (synthetic data, no download needed)
pytest -q
```

Individual steps: `python -m src.data_loader`, `src.features`, `src.baselines`, `src.train_point_model`, `src.train_quantile_model`, `src.evaluation`.

## Methodology

**Data.** [Solar Power Generation Data (Kaggle)](https://www.kaggle.com/datasets/anikannal/solar-power-generation-data): 34 days (15 May – 17 June 2020) of 15-minute generation data from 22 inverters at each of two plants, plus plant-level weather-sensor readings (ambient temperature, module temperature, irradiation). `src/data_loader.py` handles the dataset's inconsistent date formats, sums inverter `AC_POWER` to plant level, and **rescales timestamps where some inverters failed to report** (≈900 such timestamps at Plant 2) so logging gaps don't look like generation dips.

**Forecasting task.** At each 15-minute origin *t*, predict plant AC output at *t* + 1 hour using only information available at *t*. Target is normalised by plant capacity (max training-period output), so both plants share one model with a plant-ID feature. Target-time weather is **not** used as an input — that would be a nowcast with leakage, not a forecast.

**Features** (`src/features.py`). Built on a regular 15-min grid so lags are never silently misaligned by missing rows:
lagged power and irradiation (0, 15, 30 min, 1 h, 2 h, 24 h), module/ambient temperature, ramps, 1 h / 3 h rolling means and standard deviations, current clear-sky index and its recent level/variability (a cloudiness signal), yesterday's output at the target time, an empirical **clear-sky profile** (95th percentile of training-period output per time-of-day slot) at the target time, smart persistence, and cyclic time-of-day encoding. Capacity and clear-sky profiles are fitted on training data only; unit tests guard against look-ahead leakage.

**Validation.** Strict time-based split: train on 15 May – 10 June, test on 11 – 17 June. Metrics are reported on daylight steps (night output is trivially zero and would flatter every model), as MAE / RMSE in % of plant capacity.

**Point forecast** (`src/train_point_model.py`). LightGBM tuned with `RandomizedSearchCV` (40 candidates over leaves, learning rate, trees, min child samples, subsampling, L2, and L2-vs-L1 objective) with an expanding-window `TimeSeriesSplit` (4 folds), scored by MAE. Forecasts are clipped to a physical ceiling (1.1 × the highest training output at that time of day). SHAP `TreeExplainer` on the test set checks feature reliance.

**Uncertainty** (`src/train_quantile_model.py`). One LightGBM model per quantile (5, 10, 25, 50, 75, 90, 95%) with `objective="quantile"`, reusing the tuned tree hyperparameters; quantile crossing is removed by sorting. The 5th/95th percentiles form the 90% interval. A conformalized (CQR, Romano et al. 2019) version is computed from the last 5 training days for comparison.

**Weather regimes** (`src/evaluation.py`). Each daylight target step is labelled by its clear-sky index kt = observed irradiation ÷ clear-sky irradiation (1-hour smoothed): clear (kt ≥ 0.8), overcast (kt < 0.4), partly cloudy otherwise. Used for evaluation only.

## Repository structure

```
solar-power-forecast/
├── README.md
├── config.yaml                  # paths, split date, horizon, features, quantiles, regime thresholds
├── requirements.txt
├── Makefile                     # make all / test / dashboard
├── .github/workflows/tests.yml  # CI: pytest on every push
├── data/
│   ├── raw/                     # the 4 Kaggle CSVs go here (gitignored)
│   └── processed/               # merged tables + feature table (gitignored)
├── src/
│   ├── utils.py                 # config, logging, paths, JSON helpers
│   ├── data_loader.py           # load, fix dates, aggregate inverters, merge weather
│   ├── features.py              # leakage-safe supervised table for the 1h-ahead forecast
│   ├── baselines.py             # persistence, smart persistence, linear regression
│   ├── train_point_model.py     # LightGBM + RandomizedSearchCV + SHAP
│   ├── train_quantile_model.py  # LightGBM quantile models + CQR comparison
│   ├── evaluation.py            # metrics, coverage, regimes, figures, metrics.json
│   └── pipeline.py              # runs every step in order
├── app/
│   └── dashboard.py             # Streamlit + Plotly dashboard
├── tests/                       # pytest unit tests (synthetic data)
├── models/                      # trained models (gitignored)
└── reports/
    ├── metrics.json             # all headline numbers
    ├── results.md               # results tables
    ├── predictions.csv          # test-set forecasts + intervals (dashboard input)
    ├── shap_importance.csv
    ├── tuning.json
    └── figures/
```

## Tech stack

- **Python 3.10+**, `pandas`, `numpy`
- **Modeling:** `lightgbm` (point + quantile regression), `scikit-learn` (`RandomizedSearchCV`, `TimeSeriesSplit`, linear baseline)
- **Explainability:** `shap`
- **Visualisation / demo:** `matplotlib`, `plotly`, `streamlit`
- **Quality:** `pytest`, GitHub Actions CI
- No external APIs or secrets — fully reproducible offline once the dataset is downloaded.

## Limitations & what I'd add with more time

- **Small test window.** 7 test days (703 daylight forecasts) — enough to compare models, but every number above carries real sampling noise. A rolling-origin backtest over the whole period would give tighter estimates.
- **Regime-aware intervals.** Coverage falls to 78% under overcast skies. Conditioning the conformal correction on recent cloudiness (or training regime-specific quantile models) is the natural fix.
- **No weather forecast input.** A production system would add numerical weather prediction (cloud cover / irradiance forecasts); here the model only knows the past.
- **Cross-plant generalisation.** Train on Plant 1, test on Plant 2, to see whether the model transfers to a new site.

## License

MIT — see [LICENSE](LICENSE). The dataset is not redistributed here; download it from Kaggle.
