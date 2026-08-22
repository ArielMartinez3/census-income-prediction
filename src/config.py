"""Centralized configuration, hyperparameters, feature lists, and paths for Census Income ML."""

from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
MODELS_DIR: Path = OUTPUTS_DIR / "models"

# Ensure output directories exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# -----------------------------------------------------------------------------
# Dataset URL & Schema Definitions
# -----------------------------------------------------------------------------
UCI_DATASET_URL: str = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
)
LOCAL_DATASET_PATH: Path = DATA_DIR / "adult.csv"

RAW_COLUMNS: list[str] = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
]

TARGET_COLUMN: str = "income"

# Numerical & Categorical Feature Split
NUMERICAL_FEATURES: list[str] = [
    "age",
    "education_num",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
]

CATEGORICAL_FEATURES: list[str] = [
    "workclass",
    "education",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native_country",
]

# Drop redundant or non-predictive weights column
FEATURES_TO_DROP: list[str] = ["fnlwgt"]

# Target Binary Mapping
TARGET_MAP: dict[str, int] = {
    "<=50K": 0,
    ">50K": 1,
}
TARGET_MAP_INV: dict[int, str] = {0: "<=50K", 1: ">50K"}

# -----------------------------------------------------------------------------
# Hyperparameters & Pipeline Defaults
# -----------------------------------------------------------------------------
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.2

# -----------------------------------------------------------------------------
# Visualization & Logging Settings
# -----------------------------------------------------------------------------
FIGURE_DPI: int = 300
PLOT_STYLE: str = "whitegrid"

LOG_FORMAT: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT: str = "%Y-%m-%d %H:%M:%S"
