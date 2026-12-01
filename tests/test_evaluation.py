"""Unit tests for src/evaluation.py — metrics, coverage, CQR and regimes."""

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    assign_weather_regime,
    conformal_adjustment,
    empirical_coverage,
    interval_pairs,
    mae,
    mean_interval_width,
    pinball_loss,
    point_metrics,
    quantile_col,
    r2,
    rmse,
    skill_score,
)


def test_point_metrics_basic():
    y = np.array([0.0, 0.5, 1.0])
    p = np.array([0.1, 0.5, 0.7])
    assert mae(y, p) == pytest.approx(0.4 / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt((0.01 + 0.09) / 3))
    assert r2(y, y) == 1.0
    m = point_metrics(y, p)
    assert m["mae_pct"] == pytest.approx(100 * 0.4 / 3)
    assert m["n"] == 3


def test_skill_score():
    assert skill_score(6.5, 10.0) == pytest.approx(0.35)
    assert skill_score(10.0, 10.0) == 0.0


def test_empirical_coverage_counts_boundaries_as_inside():
    y = np.array([0.0, 0.5, 1.0, 2.0])
    lo = np.zeros(4)
    hi = np.ones(4)
    assert empirical_coverage(y, lo, hi) == 0.75
    assert mean_interval_width(lo, hi) == 1.0


def test_coverage_of_true_quantiles_is_nominal():
    rng = np.random.default_rng(0)
    y = rng.normal(size=200_000)
    lo, hi = np.full_like(y, -1.6449), np.full_like(y, 1.6449)  # N(0,1) 5% / 95%
    assert empirical_coverage(y, lo, hi) == pytest.approx(0.90, abs=0.005)


def test_pinball_loss():
    y = np.array([1.0])
    assert pinball_loss(y, np.array([0.0]), 0.9) == pytest.approx(0.9)  # under-prediction
    assert pinball_loss(y, np.array([2.0]), 0.9) == pytest.approx(0.1)  # over-prediction


def test_interval_pairs_and_quantile_cols():
    pairs = interval_pairs([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
    assert pairs == [(0.05, 0.95, 0.9), (0.1, 0.9, 0.8), (0.25, 0.75, 0.5)]
    assert quantile_col(0.05) == "q05"
    assert quantile_col(0.5) == "q50"


def test_conformal_adjustment_fixes_too_narrow_intervals():
    rng = np.random.default_rng(1)
    y_cal, y_test = rng.normal(size=5000), rng.normal(size=5000)
    lo, hi = -0.5, 0.5  # far too narrow for a 90% interval
    adj = conformal_adjustment(y_cal, np.full(5000, lo), np.full(5000, hi), 0.90)
    assert adj > 0
    cov = empirical_coverage(y_test, np.full(5000, lo - adj), np.full(5000, hi + adj))
    assert cov == pytest.approx(0.90, abs=0.02)


def test_conformal_adjustment_shrinks_too_wide_intervals():
    rng = np.random.default_rng(2)
    y = rng.normal(size=5000)
    adj = conformal_adjustment(y, np.full(5000, -5.0), np.full(5000, 5.0), 0.90)
    assert adj < 0


def test_assign_weather_regime(config):
    rc = config["evaluation"]["regimes"]
    n = 20
    df = pd.DataFrame({
        "PLANT": "p",
        "TARGET_TIME": pd.date_range("2020-06-01 10:00", periods=n, freq="15min"),
        "TARGET_CS_IRRADIATION": np.r_[np.full(n - 1, 1.0), 0.0],  # last step = night
        "TARGET_IRRADIATION": np.r_[np.full(7, 0.95), np.full(6, 0.6), np.full(6, 0.1), 0.0],
    })
    regime = assign_weather_regime(df, config)
    assert regime.iloc[1] == "clear"
    assert regime.iloc[9] == "partly cloudy"
    assert regime.iloc[16] == "overcast"
    assert pd.isna(regime.iloc[-1])  # below min_clear_sky_irradiation -> unlabelled
    assert rc["overcast_max_kt"] < rc["clear_min_kt"]
