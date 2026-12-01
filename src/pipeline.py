"""
pipeline.py
===========
Runs the whole project end to end, in order:

    data_loader -> features -> train_point_model -> train_quantile_model -> evaluation

Usage:
    python -m src.pipeline
"""

from __future__ import annotations

from src import data_loader, evaluation, features, train_point_model, train_quantile_model
from src.utils import setup_logging

logger = setup_logging(__name__)

STEPS = [
    ("Load & merge raw CSVs", lambda: data_loader.main([])),
    ("Feature engineering", features.main),
    ("LightGBM point model + RandomizedSearchCV + SHAP", train_point_model.main),
    ("Quantile regression intervals", train_quantile_model.main),
    ("Evaluation, calibration & regime breakdown", evaluation.main),
]


def main() -> None:
    for i, (name, step) in enumerate(STEPS, start=1):
        logger.info("=== [%d/%d] %s ===", i, len(STEPS), name)
        step()
    logger.info("Pipeline finished. Launch the dashboard with: streamlit run app/dashboard.py")


if __name__ == "__main__":
    main()
