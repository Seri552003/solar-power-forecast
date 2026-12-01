"""Unit tests for src/features.py — mostly leakage guards."""

import numpy as np
import pandas as pd

from src.features import (
    META_COLUMNS,
    apply_physical_bounds,
    build_plant_features,
    clear_sky_profile,
    feature_columns,
    to_regular_grid,
    train_test_split_by_time,
)
from tests.conftest import make_merged


def test_regular_grid_fills_gaps_with_nan(merged):
    gappy = merged.drop(index=[10, 11, 12])
    grid = to_regular_grid(gappy)
    assert len(grid) == len(merged)
    assert grid["AC_POWER"].isna().sum() == 3


def test_lag_uses_time_not_row_position(merged, config):
    """With a missing timestamp, lag-1 must be NaN, not the value two steps back."""
    gappy = merged.drop(index=[50])
    out = build_plant_features(gappy, "p", 0, config).set_index("ORIGIN_TIME")
    t_after_gap = merged.loc[51, "DATE_TIME"]
    assert np.isnan(out.loc[t_after_gap, "POWER_LAG_1"])


def test_target_is_power_h_steps_ahead(merged, config):
    h = config["forecast"]["horizon_steps"]
    out = build_plant_features(merged, "p", 0, config)
    cap = out["CAPACITY_KW"].iat[0]
    row = out.iloc[200]
    future = merged.set_index("DATE_TIME").loc[row["ORIGIN_TIME"] + pd.Timedelta(minutes=15 * h)]
    assert np.isclose(row["TARGET"] * cap, future["AC_POWER"])
    assert row["TARGET_TIME"] - row["ORIGIN_TIME"] == pd.Timedelta(minutes=15 * h)


def test_features_do_not_depend_on_the_future(config):
    """Changing data after the origin must not change any feature at the origin.
    (Origin = noon on a test-period day; the clear-sky profile and capacity are
    legitimately fit on the whole training period.)"""
    a = make_merged(seed=1)
    b = a.copy()
    cutoff = 8 * 96 + 44  # 2020-05-09 11:00, inside the test period
    b.loc[cutoff + 1:, ["AC_POWER", "IRRADIATION", "MODULE_TEMPERATURE", "AMBIENT_TEMPERATURE"]] *= 0.3
    fa = build_plant_features(a, "p", 0, config).set_index("ORIGIN_TIME")
    fb = build_plant_features(b, "p", 0, config).set_index("ORIGIN_TIME")
    origin = a.loc[cutoff, "DATE_TIME"]
    cols = feature_columns(fa.reset_index())
    pd.testing.assert_series_equal(fa.loc[origin, cols], fb.loc[origin, cols], check_names=False)
    assert fa.loc[origin, "TARGET"] != fb.loc[origin, "TARGET"]  # the target does change


def test_capacity_and_clear_sky_use_training_period_only(merged, config):
    boosted = merged.copy()
    test_mask = boosted["DATE_TIME"] >= pd.Timestamp(config["data"]["train_test_split_date"])
    boosted.loc[test_mask, "AC_POWER"] *= 5  # a huge test-period peak
    a = build_plant_features(merged, "p", 0, config)
    b = build_plant_features(boosted, "p", 0, config)
    assert a["CAPACITY_KW"].iat[0] == b["CAPACITY_KW"].iat[0]
    np.testing.assert_allclose(a["CS_POWER_TARGET"], b["CS_POWER_TARGET"])


def test_no_target_or_evaluation_columns_in_features(merged, config):
    out = build_plant_features(merged, "p", 0, config)
    feats = feature_columns(out)
    assert not set(META_COLUMNS) & set(feats)
    assert not any("TARGET_IRRADIATION" in f for f in feats)


def test_time_split_has_no_overlap(merged, config):
    out = build_plant_features(merged, "p", 0, config)
    train, test = train_test_split_by_time(out, config)
    split = pd.Timestamp(config["data"]["train_test_split_date"])
    assert train["TARGET_TIME"].max() < split
    assert test["ORIGIN_TIME"].min() >= split


def test_clear_sky_profile_is_zero_at_night(merged):
    s = merged.set_index("DATE_TIME")["IRRADIATION"]
    profile = clear_sky_profile(s, 0.95)
    assert len(profile) == 96
    assert profile.iloc[0] == 0  # midnight
    assert profile.iloc[48] > 0.5  # noon


def test_physical_bounds(merged, config):
    out = build_plant_features(merged, "p", 0, config)
    pred = np.full(len(out), 5.0)
    bounded = apply_physical_bounds(pred, out)
    assert (bounded >= 0).all()
    assert (bounded <= out["CEILING_TARGET"].to_numpy() + 1e-12).all()
    assert (bounded[~out["IS_DAYLIGHT"].to_numpy()] == 0).all()
