"""
baselines.py
============
Reference forecasts every model has to beat, all evaluated on exactly the
same time-based train/test split as LightGBM:

  * persistence        - "output in 1 hour = output now" (the standard naive
                         baseline in short-term solar forecasting)
  * smart persistence  - keep the current clear-sky index constant and project
                         it onto the clear-sky profile at the target time
                         (persistence that knows the sun moves)
  * linear regression  - ordinary least squares on the same feature set

Usage:
    python -m src.baselines      # prints baseline metrics on the test set
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import point_metrics
from src.features import apply_physical_bounds, feature_columns, load_feature_table, train_test_split_by_time
from src.utils import load_config, setup_logging

logger = setup_logging(__name__)


def persistence_forecast(df: pd.DataFrame) -> np.ndarray:
    """Predict that output at t+H equals output at t."""
    return df["POWER_LAG_0"].to_numpy()


def smart_persistence_forecast(df: pd.DataFrame) -> np.ndarray:
    """Clear-sky-index persistence (computed in features.py)."""
    return df["SMART_PERSISTENCE"].to_numpy()


def fit_linear_regression(train: pd.DataFrame, features: list[str]):
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
    model.fit(train[features], train["TARGET"])
    return model


def predict_linear(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    return apply_physical_bounds(model.predict(df[features]), df)


def main() -> None:
    config = load_config()
    table = load_feature_table(config)
    features = feature_columns(table)
    train, test = train_test_split_by_time(table, config)
    train_day = train[train["IS_DAYLIGHT"]]

    linear = fit_linear_regression(train_day, features)
    day = test["IS_DAYLIGHT"]
    preds = {
        "persistence": persistence_forecast(test),
        "smart_persistence": smart_persistence_forecast(test),
        "linear": predict_linear(linear, test, features),
    }
    for name, p in preds.items():
        m = point_metrics(test.loc[day, "TARGET"], p[day])
        logger.info("%-18s MAE %.2f%% | RMSE %.2f%% | R2 %.3f (daylight test rows)",
                    name, m["mae_pct"], m["rmse_pct"], m["r2"])


if __name__ == "__main__":
    main()
