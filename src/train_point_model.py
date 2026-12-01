"""
train_point_model.py
====================
Trains the LightGBM point forecast (1 hour ahead, both plants pooled with a
plant-ID feature):

  1. RandomizedSearchCV over LightGBM hyperparameters, scored by MAE with an
     expanding-window TimeSeriesSplit on the training period (no shuffling —
     every validation fold is strictly later than its training fold).
  2. Refit the best configuration on all training data and forecast the
     held-out test week.
  3. SHAP (TreeExplainer) on the test set to check the model relies on
     physically sensible drivers (current output, irradiation, clear-sky
     profile/time of day) rather than spurious ones.
  4. Write test-set predictions for LightGBM and all baselines to
     reports/predictions.csv.

Usage:
    python -m src.train_point_model
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, cross_val_score

from src.baselines import (
    fit_linear_regression,
    persistence_forecast,
    predict_linear,
    smart_persistence_forecast,
)
from src.evaluation import mae, point_metrics
from src.features import META_COLUMNS, apply_physical_bounds, feature_columns, load_feature_table, train_test_split_by_time
from src.utils import get_path, load_config, save_json, setup_logging

logger = setup_logging(__name__)

PARAM_DISTRIBUTIONS = {
    "n_estimators": randint(200, 1500),
    "learning_rate": loguniform(0.01, 0.1),
    "num_leaves": randint(8, 64),
    "min_child_samples": randint(10, 80),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.5, 0.5),
    "reg_lambda": loguniform(1e-3, 10),
    "objective": ["regression", "regression_l1"],
}


def base_estimator(seed: int) -> LGBMRegressor:
    return LGBMRegressor(random_state=seed, subsample_freq=1, verbose=-1, n_jobs=-1)


def tune_lightgbm(X: pd.DataFrame, y: pd.Series, config: dict) -> tuple[LGBMRegressor, dict]:
    """RandomizedSearchCV with time-series CV. Returns the refit best model and a
    summary dict (best params, CV MAE of tuned vs. default LightGBM)."""
    seed = config["project"]["random_seed"]
    pcfg = config["model"]["point_forecast"]
    cv = TimeSeriesSplit(n_splits=pcfg["cv_splits"])

    default_scores = cross_val_score(
        base_estimator(seed), X, y, cv=cv, scoring="neg_mean_absolute_error"
    )

    search = RandomizedSearchCV(
        base_estimator(seed),
        PARAM_DISTRIBUTIONS,
        n_iter=pcfg["search_iterations"],
        cv=cv,
        scoring="neg_mean_absolute_error",
        random_state=seed,
        refit=True,
        n_jobs=1,
    )
    search.fit(X, y)

    summary = {
        "best_params": search.best_params_,
        "cv_mae_pct_tuned": -100 * search.best_score_,
        "cv_mae_pct_default": -100 * float(np.mean(default_scores)),
        "search_iterations": pcfg["search_iterations"],
        "cv_splits": pcfg["cv_splits"],
    }
    logger.info(
        "RandomizedSearchCV: CV MAE %.2f%% (tuned) vs %.2f%% (LightGBM defaults)",
        summary["cv_mae_pct_tuned"], summary["cv_mae_pct_default"],
    )
    logger.info("Best params: %s", summary["best_params"])
    return search.best_estimator_, summary


def explain_with_shap(model, X: pd.DataFrame, reports_dir, figures_dir, seed: int) -> pd.DataFrame:
    """Mean |SHAP| per feature on the test set + a beeswarm summary plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    sample = X.sample(min(len(X), 2000), random_state=seed)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    importance = (
        pd.DataFrame({"feature": sample.columns, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["mean_abs_shap_pct"] = 100 * importance["mean_abs_shap"]
    importance.to_csv(reports_dir / "shap_importance.csv", index=False)

    shap.summary_plot(shap_values, sample, max_display=15, show=False, plot_size=(9, 6))
    plt.gcf().suptitle("SHAP values — LightGBM point forecast (test set)", x=0.02, ha="left", fontsize=11)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary.png", dpi=120)
    plt.close()

    logger.info("Top SHAP features: %s", ", ".join(importance["feature"].head(6)))
    return importance


def main() -> None:
    config = load_config()
    seed = config["project"]["random_seed"]
    model_dir = get_path(config["paths"]["model_dir"])
    reports_dir = get_path(config["paths"]["reports_dir"])
    figures_dir = get_path(config["paths"]["figures_dir"])

    table = load_feature_table(config)
    features = feature_columns(table)
    train, test = train_test_split_by_time(table, config)
    # The model is trained on daylight steps only; night-time output is set to 0.
    train_day = train[train["IS_DAYLIGHT"]].sort_values("ORIGIN_TIME").reset_index(drop=True)
    logger.info("Training on %d daylight rows (%d features), testing on %d rows",
                len(train_day), len(features), len(test))

    model, tuning = tune_lightgbm(train_day[features], train_day["TARGET"], config)
    joblib.dump(model, model_dir / "lgbm_point.joblib")
    save_json({**tuning, "features": features}, reports_dir / "tuning.json")

    lgbm_pred = apply_physical_bounds(model.predict(test[features]), test)

    linear = fit_linear_regression(train_day, features)
    joblib.dump(linear, model_dir / "linear_baseline.joblib")

    preds = test[META_COLUMNS].copy()
    preds["persistence"] = persistence_forecast(test)
    preds["smart_persistence"] = smart_persistence_forecast(test)
    preds["linear"] = predict_linear(linear, test, features)
    preds["lgbm"] = lgbm_pred
    preds.to_csv(reports_dir / "predictions.csv", index=False, float_format="%.6g")

    day = test["IS_DAYLIGHT"].to_numpy()
    m = point_metrics(test.loc[day, "TARGET"], lgbm_pred[day])
    persist_mae = mae(test.loc[day, "TARGET"], preds.loc[day, "persistence"])
    logger.info("Test (daylight): LightGBM MAE %.2f%% | persistence MAE %.2f%% | R2 %.3f",
                m["mae_pct"], 100 * persist_mae, m["r2"])

    explain_with_shap(model, test.loc[day, features], reports_dir, figures_dir, seed)


if __name__ == "__main__":
    main()
