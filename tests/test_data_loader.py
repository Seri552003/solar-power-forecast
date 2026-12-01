"""Unit tests for src/data_loader.py."""

import pandas as pd

from src.data_loader import _parse_datetime_column, load_generation_data


def test_parses_both_datetime_formats():
    a = _parse_datetime_column(pd.Series(["15-05-2020 00:15", "16-05-2020 13:45"]))
    b = _parse_datetime_column(pd.Series(["2020-05-15 00:15:00", "2020-05-16 13:45:00"]))
    assert list(a) == list(b)
    assert a.iloc[1] == pd.Timestamp("2020-05-16 13:45")


def test_generation_rescaled_for_missing_inverters(tmp_path):
    rows = [
        # t1: both inverters report
        ("2020-05-15 12:00:00", "inv_a", 100.0, 10.0),
        ("2020-05-15 12:00:00", "inv_b", 100.0, 10.0),
        # t2: only one of the two inverters reports
        ("2020-05-15 12:15:00", "inv_a", 100.0, 10.0),
    ]
    df = pd.DataFrame(rows, columns=["DATE_TIME", "SOURCE_KEY", "DC_POWER", "AC_POWER"])
    df.to_csv(tmp_path / "gen.csv", index=False)

    raw = load_generation_data(tmp_path, "gen.csv")
    assert list(raw["AC_POWER"]) == [20.0, 10.0]

    scaled = load_generation_data(tmp_path, "gen.csv", n_inverters=2)
    assert list(scaled["AC_POWER"]) == [20.0, 20.0]
    assert list(scaled["N_INVERTERS_REPORTING"]) == [2, 1]
