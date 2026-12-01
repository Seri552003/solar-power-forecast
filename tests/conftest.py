"""Shared fixtures: small synthetic plant tables, so tests never need the Kaggle data."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.utils import load_config


@pytest.fixture
def config():
    cfg = copy.deepcopy(load_config())
    cfg["data"]["train_test_split_date"] = "2020-05-08"
    return cfg


def make_merged(days: int = 10, seed: int = 0, start: str = "2020-05-01") -> pd.DataFrame:
    """A merged plant table shaped like data_loader's output: bell-shaped daily
    irradiation with random cloudiness, power proportional to irradiation."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(start, periods=96 * days, freq="15min")
    hour = t.hour + t.minute / 60
    clear = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    cloud = np.repeat(rng.uniform(0.4, 1.0, days), 96) * rng.uniform(0.85, 1.0, len(t))
    irr = clear * cloud
    return pd.DataFrame({
        "DATE_TIME": t,
        "PLANT": "plant_test",
        "AC_POWER": 1000 * irr,
        "DC_POWER": 1030 * irr,
        "N_INVERTERS_REPORTING": 22,
        "AMBIENT_TEMPERATURE": 25 + 5 * clear,
        "MODULE_TEMPERATURE": 25 + 25 * irr,
        "IRRADIATION": irr,
    })


@pytest.fixture
def merged():
    return make_merged()
