"""
utils.py
========
Week 1 deliverable.

Shared helpers used across the project: config loading, logging setup, and
repo-relative path resolution. Keeping this in one place means every other
module (data_loader.py, features.py, train_*.py, evaluation.py) configures
itself the same way instead of re-implementing path/config handling.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(config_path: Path = CONFIG_PATH) -> dict:
    """Load the project's central config.yaml."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def get_path(relative_path: str) -> Path:
    """Resolve a path from config.yaml (e.g. config['paths']['raw_dir'])
    relative to the repo root, creating parent directories if needed."""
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


if __name__ == "__main__":
    # Quick sanity check: `python -m src.utils` should print the loaded config.
    logger = setup_logging(__name__)
    config = load_config()
    logger.info("Loaded config for project: %s", config["project"]["name"])
    logger.info("Raw data dir resolves to: %s", get_path(config["paths"]["raw_dir"]))
