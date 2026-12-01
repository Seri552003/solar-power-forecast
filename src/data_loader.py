"""
data_loader.py
===============
Loads the raw Kaggle "Solar Power Generation Data" CSVs
(https://www.kaggle.com/datasets/anikannal/solar-power-generation-data),
aggregates inverter-level generation data up to a single plant-level power
series, merges it with the plant's weather-sensor readings, and writes a
clean modeling table to data/processed/.

Expected input files (place in data/raw/, see config.yaml -> data.plants):
    Plant_1_Generation_Data.csv
    Plant_1_Weather_Sensor_Data.csv
    Plant_2_Generation_Data.csv
    Plant_2_Weather_Sensor_Data.csv

Known dataset quirk: the DATE_TIME column is NOT formatted consistently
across all four files (Plant 1's generation file uses DD-MM-YYYY HH:MM,
while the others use YYYY-MM-DD HH:MM:SS). `_parse_datetime_column` tries
multiple formats so this doesn't silently corrupt timestamps.

Usage:
    python -m src.data_loader
    python -m src.data_loader --plant plant_2
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from src.utils import get_path, load_config, setup_logging

logger = setup_logging(__name__)

# Formats seen across the different CSVs in this dataset — tried in order.
KNOWN_DATETIME_FORMATS = [
    "%d-%m-%Y %H:%M",
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
]


def _parse_datetime_column(series: pd.Series) -> pd.Series:
    """Parse DATE_TIME trying several known formats before falling back to
    pandas' general inference, so a format change doesn't fail silently."""
    for fmt in KNOWN_DATETIME_FORMATS:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if parsed.notna().mean() > 0.99:  # this format matched almost everything
            return parsed

    logger.warning(
        "No known DATE_TIME format matched cleanly for this file; "
        "falling back to pandas' general datetime inference."
    )
    return pd.to_datetime(series, errors="coerce")


def load_generation_data(raw_dir, filename: str, n_inverters: int | None = None) -> pd.DataFrame:
    """Load inverter-level generation data and aggregate to plant level.

    Each timestamp has one row per inverter (SOURCE_KEY); we sum AC_POWER
    and DC_POWER across inverters to get total plant output per timestamp,
    which is the quantity we actually want to forecast.

    Some timestamps are missing rows for a few inverters (a logging gap, not a
    real drop in generation). Summing naively would create artificial dips in
    plant output, so when `n_inverters` is given the sum is rescaled by
    n_inverters / inverters_reporting.
    """
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset from "
            "https://www.kaggle.com/datasets/anikannal/solar-power-generation-data "
            "and place the CSVs in data/raw/ (see config.yaml -> data.plants)."
        )

    df = pd.read_csv(path)
    df["DATE_TIME"] = _parse_datetime_column(df["DATE_TIME"])
    df = df.dropna(subset=["DATE_TIME"])

    plant_level = (
        df.groupby("DATE_TIME")
        .agg(
            AC_POWER=("AC_POWER", "sum"),
            DC_POWER=("DC_POWER", "sum"),
            N_INVERTERS_REPORTING=("SOURCE_KEY", "nunique"),
        )
        .reset_index()
        .sort_values("DATE_TIME")
    )

    if n_inverters:
        scale = n_inverters / plant_level["N_INVERTERS_REPORTING"]
        n_partial = int((scale > 1).sum())
        if n_partial:
            logger.info(
                "%d timestamps had fewer than %d inverters reporting; rescaled their totals.",
                n_partial, n_inverters,
            )
        plant_level["AC_POWER"] *= scale
        plant_level["DC_POWER"] *= scale

    logger.info(
        "Loaded generation data from %s: %d inverter-rows -> %d plant-level timestamps",
        filename, len(df), len(plant_level),
    )
    return plant_level


def load_weather_data(raw_dir, filename: str) -> pd.DataFrame:
    """Load plant-level weather-sensor data (one row per timestamp already,
    since there's a single weather sensor per plant)."""
    path = raw_dir / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the dataset from "
            "https://www.kaggle.com/datasets/anikannal/solar-power-generation-data "
            "and place the CSVs in data/raw/ (see config.yaml -> data.plants)."
        )

    df = pd.read_csv(path)
    df["DATE_TIME"] = _parse_datetime_column(df["DATE_TIME"])
    df = df.dropna(subset=["DATE_TIME"])

    weather = df[
        ["DATE_TIME", "AMBIENT_TEMPERATURE", "MODULE_TEMPERATURE", "IRRADIATION"]
    ].drop_duplicates(subset="DATE_TIME").sort_values("DATE_TIME")

    logger.info("Loaded weather data from %s: %d timestamps", filename, len(weather))
    return weather


def build_plant_table(
    plant_config: dict, raw_dir, processed_dir, n_inverters: int | None = None
) -> pd.DataFrame:
    """Merge one plant's generation + weather data into a single modeling
    table and write it to data/processed/{plant_name}_merged.csv."""
    generation = load_generation_data(raw_dir, plant_config["generation_file"], n_inverters)
    weather = load_weather_data(raw_dir, plant_config["weather_file"])

    merged = pd.merge(generation, weather, on="DATE_TIME", how="inner")
    merged = merged.sort_values("DATE_TIME").reset_index(drop=True)
    merged.insert(1, "PLANT", plant_config["name"])

    n_dropped = len(generation) - len(merged)
    if n_dropped > 0:
        logger.warning(
            "%d generation timestamps had no matching weather reading and were dropped.",
            n_dropped,
        )

    out_path = processed_dir / f"{plant_config['name']}_merged.csv"
    merged.to_csv(out_path, index=False)
    logger.info("Wrote merged table for %s -> %s (%d rows)", plant_config["name"], out_path, len(merged))

    return merged


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge Kaggle solar generation + weather CSVs into a modeling table."
    )
    parser.add_argument(
        "--plant",
        help="Plant name from config.yaml (e.g. plant_1). Default: process all configured plants.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = load_config()

    raw_dir = get_path(config["paths"]["raw_dir"])
    processed_dir = get_path(config["paths"]["processed_dir"])
    all_plants = config["data"]["plants"]

    plants_to_process = (
        [p for p in all_plants if p["name"] == args.plant] if args.plant else all_plants
    )
    if not plants_to_process:
        logger.error("No matching plant found in config.yaml for --plant '%s'", args.plant)
        sys.exit(1)

    n_inverters = config["data"].get("n_inverters_per_plant")
    for plant_config in plants_to_process:
        build_plant_table(plant_config, raw_dir, processed_dir, n_inverters)

    logger.info("Done. Processed table(s) written to %s", processed_dir)


if __name__ == "__main__":
    main()
