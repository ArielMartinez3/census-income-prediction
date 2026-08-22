"""Dataset loader, caching mechanism, missing value cleaner, and train/test splitter."""

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FEATURES_TO_DROP,
    LOCAL_DATASET_PATH,
    RANDOM_STATE,
    RAW_COLUMNS,
    TARGET_COLUMN,
    TARGET_MAP,
    TEST_SIZE,
    UCI_DATASET_URL,
)

logger = logging.getLogger(__name__)


def load_dataset(
    url: str = UCI_DATASET_URL,
    cache_path: Path = LOCAL_DATASET_PATH,
    force_download: bool = False,
) -> pd.DataFrame:
    """Load Adult Census Income dataset with local disk caching.

    Args:
        url: Dataset URL.
        cache_path: Local file path where CSV is cached.
        force_download: If True, re-downloads even if cached file exists.

    Returns:
        Cleaned raw pandas DataFrame.
    """
    if cache_path.exists() and not force_download:
        logger.info("Loading cached Census Income dataset from: %s", cache_path)
        df = pd.read_csv(cache_path)
    else:
        logger.info("Downloading Census Income dataset from: %s", url)
        df = pd.read_csv(
            url,
            names=RAW_COLUMNS,
            na_values=" ?",
            skipinitialspace=True,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache_path, index=False)
        logger.info("Dataset cached to: %s", cache_path)

    # Clean whitespace and strip strings across all object columns
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()

    # Impute missing '?' strings with 'Unspecified'
    df = df.replace("?", "Unspecified").replace("nan", "Unspecified")

    # Filter invalid target rows if any
    df = df[df[TARGET_COLUMN].isin(["<=50K", ">50K"])].copy()

    logger.info(
        "Dataset loaded -- %d rows, %d columns. Target distribution:\n%s",
        len(df),
        len(df.columns),
        df[TARGET_COLUMN].value_counts().to_string(),
    )
    return df


def prepare_features_and_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features X and target y, encode target to binary (0/1).

    Args:
        df: Raw Census DataFrame.

    Returns:
        Tuple of (X features DataFrame, y binary target Series).
    """
    # Drop target and non-predictive weights
    drop_cols = [TARGET_COLUMN] + [c for c in FEATURES_TO_DROP if c in df.columns]
    x = df.drop(columns=drop_cols).copy()

    # Map target string to binary 0/1
    y = df[TARGET_COLUMN].map(TARGET_MAP).astype(int)

    return x, y


def split_data(
    x: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform a stratified train/test split.

    Args:
        x: Features DataFrame.
        y: Target Series.
        test_size: Test proportion (default 0.20).
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (x_train, x_test, y_train, y_test).
    """
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    logger.info(
        "Stratified Train/Test split -- Train: %d, Test: %d (test_size=%.2f)",
        len(x_train),
        len(x_test),
        test_size,
    )
    return x_train, x_test, y_train, y_test
