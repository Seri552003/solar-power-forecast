"""
utils.py
========
Shared helpers used across the project: config loading, logging setup,
repo-relative path resolution and small JSON/IO helpers. Keeping this in one
place means every other module configures itself the same way.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Load the project's central config.yaml."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_path(relative_path: str) -> Path:
    """Resolve a directory path from config.yaml (e.g. config['paths']['raw_dir'])
    relative to the repo root, creating it if needed."""
    path = REPO_ROOT / relative_path
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(name: str) -> logging.Logger:
    """Return a module-level logger with consistent formatting."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return logging.getLogger(name)


def _to_builtin(obj):
    """Make numpy scalars/arrays JSON-serialisable."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    # Quick sanity check: `python -m src.utils` should print the loaded config.
    logger = setup_logging(__name__)
    config = load_config()
    logger.info("Loaded config for project: %s", config["project"]["name"])
    logger.info("Raw data dir resolves to: %s", get_path(config["paths"]["raw_dir"]))
