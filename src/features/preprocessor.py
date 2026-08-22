"""Feature engineering and ColumnTransformer preprocessing pipeline."""

import logging
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES

logger = logging.getLogger(__name__)


def build_preprocessor(
    numerical_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> ColumnTransformer:
    """Build a Scikit-Learn ColumnTransformer for tabular features.

    Applies StandardScaler to continuous numerical features and OneHotEncoder
    to categorical features with handle_unknown='ignore' to prevent inference crashes.

    Args:
        numerical_cols: List of numerical feature names.
        categorical_cols: List of categorical feature names.

    Returns:
        Configured ColumnTransformer instance.
    """
    if numerical_cols is None:
        numerical_cols = NUMERICAL_FEATURES
    if categorical_cols is None:
        categorical_cols = CATEGORICAL_FEATURES

    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )

    logger.info(
        "Built ColumnTransformer with %d numerical & %d categorical columns.",
        len(numerical_cols),
        len(categorical_cols),
    )
    return preprocessor
