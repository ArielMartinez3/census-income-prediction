#!/usr/bin/env python3
"""Train and benchmark Census Income classification models.

End-to-end orchestrator that:
1. Downloads / loads Census dataset
2. Preprocesses tabular features with ColumnTransformer
3. Solves class imbalance using SMOTE
4. Trains LightGBM, XGBoost, and Random Forest classifiers
5. Generates evaluation figures (ROC curves, confusion matrix, feature importances)
6. Serializes the top model pipeline to outputs/models/best_model.joblib

Usage::

    python train.py
    python train.py --force-download
"""

import argparse
import logging
import sys
import time

from src.config import LOG_DATE_FORMAT, LOG_FORMAT
from src.data.loader import load_dataset, prepare_features_and_target, split_data
from src.models.trainer import save_best_model, train_and_evaluate_all
from src.visualization.plots import (
    plot_confusion_matrices,
    plot_feature_importance,
    plot_roc_curves,
    plot_target_distribution,
)

logger = logging.getLogger("census_income")


def _setup_logging() -> None:
    """Configure root logger."""
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train & benchmark Census Income ML classifiers."
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download dataset from UCI repository.",
    )
    return parser.parse_args()


def main() -> None:
    """Run full training pipeline."""
    _setup_logging()
    args = parse_args()
    start_time = time.perf_counter()

    logger.info("=" * 60)
    logger.info("CENSUS INCOME ML -- Tabular Classification Pipeline")
    logger.info("=" * 60)

    # 1. Load Dataset
    df = load_dataset(force_download=args.force_download)

    # 2. Extract X and y
    x, y = prepare_features_and_target(df)

    # 3. Plot target class distribution
    plot_target_distribution(y)

    # 4. Stratified Train / Test Split
    x_train, x_test, y_train, y_test = split_data(x, y)

    # 5. Train & Evaluate Models
    results_df, details = train_and_evaluate_all(x_train, x_test, y_train, y_test)

    logger.info("\n" + "=" * 60)
    logger.info("BENCHMARK COMPARISON TABLE")
    logger.info("=" * 60)
    logger.info("\n%s\n", results_df.to_string(index=False))

    # 6. Evaluation Plots
    plot_confusion_matrices(details)
    plot_roc_curves(details, y_test)

    # 7. Save Best Model & Feature Importances
    best_name = results_df.iloc[0]["Model"]
    best_pipeline = details[best_name]["pipeline"]
    plot_feature_importance(best_pipeline)

    save_path = save_best_model(details, results_df)

    elapsed = time.perf_counter() - start_time
    logger.info("=" * 60)
    logger.info("Pipeline complete in %.2f seconds.", elapsed)
    logger.info("Best model (%s) saved to: %s", best_name, save_path)
    logger.info("Figures saved to: outputs/figures/")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
