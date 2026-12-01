"""
features.py
===========
Turns the merged per-plant tables from src/data_loader.py into a supervised
learning table for a `horizon_steps`-ahead forecast (default: 1 hour ahead).

Every row is a *forecast origin* t. Features only use information available at
t (current/lagged power and weather, rolling stats, and deterministic
time-of-day information about the target time t+H). The target is the plant's
AC output at t+H, normalised by plant capacity so both plants share one scale.

Leakage guards:
  * Plant capacity and the clear-sky profiles are computed from the TRAINING
    period only.
  * Lags/rolling windows are computed on a regular 15-min grid, so a missing
    timestamp can never make "lag 1" silently point two steps back.
  * Target-time weather (TARGET_IRRADIATION etc.) is kept for evaluation —
    the weather-regime breakdown — and is never used as a model feature.

Usage:
    python -m src.features
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils import get_path, load_config, setup_logging

logger = setup_logging(__name__)

STEPS_PER_DAY = 96  # 24h of 15-min steps

# Columns kept for evaluation / the dashboard but never fed to the model.
META_COLUMNS = [
    "ORIGIN_TIME",
    "TARGET_TIME",
    "PLANT",
    "TARGET",
    "TARGET_IRRADIATION",
    "TARGET_CS_IRRADIATION",
    "CAPACITY_KW",
    "IS_DAYLIGHT",
    "CEILING_TARGET",
]

# Forecasts are capped at this multiple of the highest output seen at the same
# time of day during training — a physical ceiling that stops tree models from
# predicting e.g. 40% of capacity in the first minutes after sunrise.
CEILING_MARGIN = 1.1


def to_regular_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex one plant's table to a complete 15-min grid (gaps become NaN)."""
    df = df.set_index("DATE_TIME").sort_index()
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="15min", name="DATE_TIME")
    return df.reindex(full_index)


def clear_sky_profile(series: pd.Series, quantile: float) -> pd.Series:
    """Empirical clear-sky profile: a high quantile of `series` for each
    15-min time-of-day slot. Fit this on training data only."""
    slot = series.index.hour * 4 + series.index.minute // 15
    profile = series.groupby(slot).quantile(quantile)
    return profile.reindex(range(STEPS_PER_DAY)).fillna(0.0)


def _cyclic(values, period: int, prefix: str) -> dict:
    angle = 2 * np.pi * np.asarray(values) / period
    return {f"{prefix}_SIN": np.sin(angle), f"{prefix}_COS": np.cos(angle)}


def build_plant_features(
    merged: pd.DataFrame,
    plant_name: str,
    plant_id: int,
    config: dict,
) -> pd.DataFrame:
    """Build the supervised table for a single plant."""
    horizon = config["forecast"]["horizon_steps"]
    lags = config["features"]["lag_steps"]
    windows = config["features"]["rolling_windows_steps"]
    cs_q = config["features"]["clear_sky_quantile"]
    split_date = pd.Timestamp(config["data"]["train_test_split_date"])

    grid = to_regular_grid(merged)
    train_part = grid[grid.index < split_date]

    capacity = float(train_part["AC_POWER"].max())
    power = grid["AC_POWER"] / capacity
    irr = grid["IRRADIATION"]
    mod_t = grid["MODULE_TEMPERATURE"]
    amb_t = grid["AMBIENT_TEMPERATURE"]

    cs_power = clear_sky_profile(power[power.index < split_date], cs_q)
    cs_irr = clear_sky_profile(irr[irr.index < split_date], cs_q)
    max_power = clear_sky_profile(power[power.index < split_date], 1.0)

    slot_origin = grid.index.hour * 4 + grid.index.minute // 15
    slot_target = (slot_origin + horizon) % STEPS_PER_DAY
    cs_power_origin = cs_power.reindex(slot_origin).to_numpy()
    cs_power_target = cs_power.reindex(slot_target).to_numpy()
    cs_irr_origin = cs_irr.reindex(slot_origin).to_numpy()
    cs_irr_target = cs_irr.reindex(slot_target).to_numpy()

    feats: dict[str, np.ndarray | pd.Series] = {}

    # --- lagged power & weather (known at origin) ---
    for k in lags:
        feats[f"POWER_LAG_{k}"] = power.shift(k)
        feats[f"IRR_LAG_{k}"] = irr.shift(k)
    feats["MODULE_TEMP"] = mod_t
    feats["AMBIENT_TEMP"] = amb_t
    feats["MODULE_MINUS_AMBIENT"] = mod_t - amb_t

    # --- ramps & rolling stats (trailing windows ending at origin) ---
    feats["POWER_DIFF_1"] = power - power.shift(1)
    feats["IRR_DIFF_1"] = irr - irr.shift(1)
    for w in windows:
        feats[f"POWER_ROLL_MEAN_{w}"] = power.rolling(w, min_periods=1).mean()
        feats[f"IRR_ROLL_MEAN_{w}"] = irr.rolling(w, min_periods=1).mean()
        feats[f"IRR_ROLL_STD_{w}"] = irr.rolling(w, min_periods=2).std()
        feats[f"MODULE_TEMP_ROLL_MEAN_{w}"] = mod_t.rolling(w, min_periods=1).mean()

    # --- clear-sky index at origin: "how sunny is it right now vs. a clear day" ---
    with np.errstate(divide="ignore", invalid="ignore"):
        kt_power = np.where(cs_power_origin > 0.05, power / cs_power_origin, np.nan)
        kt_irr = np.where(cs_irr_origin > 0.05, irr / cs_irr_origin, np.nan)
    feats["KT_POWER_ORIGIN"] = np.clip(kt_power, 0, 1.5)
    feats["KT_IRR_ORIGIN"] = np.clip(kt_irr, 0, 1.5)
    # Recent cloudiness: level and variability of the clear-sky index over the
    # trailing windows (a "what kind of weather are we in" signal).
    kt_irr_series = pd.Series(feats["KT_IRR_ORIGIN"], index=grid.index)
    for w in windows:
        feats[f"KT_IRR_ROLL_MEAN_{w}"] = kt_irr_series.rolling(w, min_periods=1).mean()
        feats[f"KT_IRR_ROLL_STD_{w}"] = kt_irr_series.rolling(w, min_periods=2).std()

    # Same time-of-day as the TARGET, one day earlier (known at the origin).
    feats["POWER_TARGET_YESTERDAY"] = power.shift(STEPS_PER_DAY - horizon)
    feats["IRR_TARGET_YESTERDAY"] = irr.shift(STEPS_PER_DAY - horizon)

    # --- deterministic information about the TARGET time ---
    feats["CS_POWER_TARGET"] = cs_power_target
    feats["CS_IRR_TARGET"] = cs_irr_target
    feats["CS_POWER_ORIGIN"] = cs_power_origin
    # "smart persistence": current clear-sky index projected onto the target time
    feats["SMART_PERSISTENCE"] = np.nan_to_num(feats["KT_POWER_ORIGIN"], nan=0.0) * cs_power_target
    feats["HOUR_TARGET"] = slot_target / 4.0
    feats.update(_cyclic(slot_target, STEPS_PER_DAY, "TOD_TARGET"))
    feats["PLANT_ID"] = np.full(len(grid), plant_id)

    out = pd.DataFrame(feats, index=grid.index)

    # --- target & evaluation-only metadata ---
    out["ORIGIN_TIME"] = grid.index
    out["TARGET_TIME"] = grid.index + pd.Timedelta(minutes=15 * horizon)
    out["PLANT"] = plant_name
    out["TARGET"] = power.shift(-horizon)
    out["TARGET_IRRADIATION"] = irr.shift(-horizon)
    out["TARGET_CS_IRRADIATION"] = cs_irr_target
    out["CAPACITY_KW"] = capacity
    min_cs = config["evaluation"]["daylight_min_clear_sky"]
    out["IS_DAYLIGHT"] = cs_power_target > min_cs
    out["CEILING_TARGET"] = CEILING_MARGIN * max_power.reindex(slot_target).to_numpy()

    # Need a target and a current observation to make a forecast at all.
    out = out.dropna(subset=["TARGET", "POWER_LAG_0"]).reset_index(drop=True)
    logger.info(
        "%s: capacity %.0f kW (train max), %d forecast rows (%d daylight)",
        plant_name, capacity, len(out), int(out["IS_DAYLIGHT"].sum()),
    )
    return out


def apply_physical_bounds(pred, df: pd.DataFrame) -> np.ndarray:
    """Clip forecasts to [0, ceiling] and set night-time forecasts to 0."""
    pred = np.clip(np.asarray(pred, dtype=float), 0, df["CEILING_TARGET"].to_numpy())
    return np.where(df["IS_DAYLIGHT"].to_numpy(), pred, 0.0)


def feature_columns(df: pd.DataFrame) -> list[str]:
    """All model input columns (everything except target/metadata)."""
    return [c for c in df.columns if c not in META_COLUMNS]


def build_feature_table(config: dict | None = None, processed_dir=None) -> pd.DataFrame:
    """Build features for every configured plant and stack them."""
    config = config or load_config()
    processed_dir = processed_dir or get_path(config["paths"]["processed_dir"])
    frames = []
    for plant_id, plant_cfg in enumerate(config["data"]["plants"]):
        path = processed_dir / f"{plant_cfg['name']}_merged.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found — run `python -m src.data_loader` first.")
        merged = pd.read_csv(path, parse_dates=["DATE_TIME"])
        frames.append(build_plant_features(merged, plant_cfg["name"], plant_id, config))
    table = pd.concat(frames, ignore_index=True)
    return table.sort_values(["ORIGIN_TIME", "PLANT"]).reset_index(drop=True)


def train_test_split_by_time(df: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Time-based split on the TARGET time: no target in the training set
    lies on or after the split date."""
    split = pd.Timestamp(config["data"]["train_test_split_date"])
    train = df[df["TARGET_TIME"] < split]
    test = df[df["ORIGIN_TIME"] >= split]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def load_feature_table(config: dict | None = None) -> pd.DataFrame:
    config = config or load_config()
    path = get_path(config["paths"]["processed_dir"]) / "features.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run `python -m src.features` first.")
    return pd.read_csv(path, parse_dates=["ORIGIN_TIME", "TARGET_TIME"])


def main() -> None:
    config = load_config()
    table = build_feature_table(config)
    out_path = get_path(config["paths"]["processed_dir"]) / "features.csv"
    table.to_csv(out_path, index=False)
    train, test = train_test_split_by_time(table, config)
    logger.info(
        "Wrote %s: %d rows, %d features | train %d rows, test %d rows",
        out_path, len(table), len(feature_columns(table)), len(train), len(test),
    )


if __name__ == "__main__":
    main()
