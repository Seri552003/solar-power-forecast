"""
train_quantile_model.py
=======================
Prediction intervals via LightGBM quantile (pinball-loss) regression, one
model per quantile in config.model.quantile_regression.quantiles. The 5th and
95th percentile models together give a 90% prediction interval.

For comparison, a second set of intervals is built with split-conformal
quantile regression (CQR, Romano et al. 2019):

  1. Hold out the last `calibration_days` of the training period.
  2. Fit the quantile models on the remaining (earlier) training data.
  3. On the calibration days, measure how far outside each raw interval the
     truth falls, and take the finite-sample-corrected nominal quantile of
     that distance.
  4. Widen (or shrink) every test-set interval by that amount.

Nothing from the test week is used to fit or calibrate either version. Both
are written to reports/predictions.csv (`raw_qXX` and `cqr_qXX`); the plain
`qXX` columns hold whichever `primary_interval_method` config.yaml selects.

Usage:
    python -m src.train_quantile_model      (after src.train_point_model)
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from src.evaluation import (
    conformal_adjustment,
    empirical_coverage,
    interval_pairs,
    quantile_col,
)
from src.features import apply_physical_bounds, feature_columns, load_feature_table, train_test_split_by_time
from src.utils import get_path, load_config, load_json, save_json, setup_logging

logger = setup_logging(__name__)


def quantile_params(reports_dir) -> dict:
    """Reuse the tree-structure hyperparameters found by RandomizedSearchCV for
    the point model (the objective is replaced by the quantile loss)."""
    tuning_path = reports_dir / "tuning.json"
    if not tuning_path.exists():
        raise FileNotFoundError(f"{tuning_path} not found — run src.train_point_model first.")
    params = dict(load_json(tuning_path)["best_params"])
    params.pop("objective", None)
    return params


def fit_quantile_models(X, y, quantiles, params, seed) -> dict[float, LGBMRegressor]:
    models = {}
    for q in quantiles:
        model = LGBMRegressor(
            objective="quantile", alpha=q, random_state=seed, subsample_freq=1,
            verbose=-1, n_jobs=-1, **params,
        )
        models[q] = model.fit(X, y)
    return models


def predict_quantiles(models: dict, df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Predict all quantiles, clip to physical range and sort each row so
    quantiles never cross (q05 <= q10 <= ... <= q95)."""
    qs = sorted(models)
    raw = np.column_stack(
        [apply_physical_bounds(models[q].predict(df[features]), df) for q in qs]
    )
    raw = np.sort(raw, axis=1)
    return pd.DataFrame(raw, columns=[quantile_col(q) for q in qs], index=df.index)


def calibrate_intervals(
    q_calib: pd.DataFrame, y_calib: pd.Series, q_test: pd.DataFrame, quantiles: list[float]
) -> tuple[pd.DataFrame, dict]:
    """Apply a CQR adjustment to each symmetric interval pair."""
    calibrated = q_test.copy()
    adjustments = {}
    for lo, hi, nominal in interval_pairs(quantiles):
        lo_c, hi_c = quantile_col(lo), quantile_col(hi)
        adj = conformal_adjustment(y_calib, q_calib[lo_c], q_calib[hi_c], nominal)
        calibrated[lo_c] = np.clip(q_test[lo_c] - adj, 0, None)
        calibrated[hi_c] = q_test[hi_c] + adj
        adjustments[f"{nominal:.2f}"] = {
            "adjustment_pct_of_capacity": 100 * adj,
            "calibration_coverage_before": empirical_coverage(y_calib, q_calib[lo_c], q_calib[hi_c]),
        }
    # Keep the intervals nested after adjustment.
    calibrated[:] = np.sort(calibrated.to_numpy(), axis=1)
    return calibrated, adjustments


def main() -> None:
    config = load_config()
    seed = config["project"]["random_seed"]
    qcfg = config["model"]["quantile_regression"]
    quantiles = sorted(qcfg["quantiles"])
    model_dir = get_path(config["paths"]["model_dir"])
    reports_dir = get_path(config["paths"]["reports_dir"])

    table = load_feature_table(config)
    features = feature_columns(table)
    train, test = train_test_split_by_time(table, config)
    train_day = train[train["IS_DAYLIGHT"]]
    params = quantile_params(reports_dir)

    split = pd.Timestamp(config["data"]["train_test_split_date"])
    calib_start = split - pd.Timedelta(days=qcfg["calibration_days"])
    proper = train_day[train_day["TARGET_TIME"] < calib_start]
    calib = train_day[train_day["ORIGIN_TIME"] >= calib_start]
    logger.info("Quantile models: fit on %d rows (< %s), conformal calibration on %d rows (last %d train days)",
                len(proper), calib_start.date(), len(calib), qcfg["calibration_days"])

    models = fit_quantile_models(proper[features], proper["TARGET"], quantiles, params, seed)
    joblib.dump(models, model_dir / "lgbm_quantiles.joblib")

    q_test_raw = predict_quantiles(models, test, features)
    q_calib = predict_quantiles(models, calib, features)
    q_test_cqr, adjustments = calibrate_intervals(q_calib, calib["TARGET"], q_test_raw, quantiles)

    method = qcfg.get("primary_interval_method", "quantile")
    if method not in ("quantile", "conformal"):
        raise ValueError(f"primary_interval_method must be 'quantile' or 'conformal', got {method!r}")
    q_test = q_test_cqr if method == "conformal" else q_test_raw

    save_json(
        {
            "quantiles": quantiles,
            "primary_interval_method": method,
            "fit_rows": int(len(proper)),
            "calibration_rows": int(len(calib)),
            "conformal_adjustments": adjustments,
        },
        reports_dir / "quantile_calibration.json",
    )

    preds_path = reports_dir / "predictions.csv"
    preds = pd.read_csv(preds_path, parse_dates=["ORIGIN_TIME", "TARGET_TIME"])
    if len(preds) != len(test):
        raise RuntimeError("predictions.csv is out of date — re-run src.train_point_model first.")
    preds = preds.drop(columns=[c for c in preds.columns if c.startswith(("q", "raw_q", "cqr_q"))])
    for col in q_test.columns:
        preds[col] = q_test[col].to_numpy()
        preds[f"raw_{col}"] = q_test_raw[col].to_numpy()
        preds[f"cqr_{col}"] = q_test_cqr[col].to_numpy()
    preds.to_csv(preds_path, index=False, float_format="%.6g")

    day = test["IS_DAYLIGHT"].to_numpy()
    y = test.loc[day, "TARGET"]
    for lo, hi, nominal in interval_pairs(quantiles):
        lo_c, hi_c = quantile_col(lo), quantile_col(hi)
        logger.info(
            "%2.0f%% interval: test coverage quantile regression %.1f%% | conformal (CQR) %.1f%%",
            100 * nominal,
            100 * empirical_coverage(y, q_test_raw.loc[day, lo_c], q_test_raw.loc[day, hi_c]),
            100 * empirical_coverage(y, q_test_cqr.loc[day, lo_c], q_test_cqr.loc[day, hi_c]),
        )


if __name__ == "__main__":
    main()
