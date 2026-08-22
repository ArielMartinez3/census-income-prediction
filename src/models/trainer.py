"""Multi-model benchmarking, SMOTE class balancing, and model serialization."""

import logging
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RANDOM_STATE
from src.features.preprocessor import build_preprocessor

logger = logging.getLogger(__name__)


def _build_candidate_pipelines() -> dict[str, ImbPipeline]:
    """Create named imblearn pipelines bundling Preprocessor + SMOTE + Classifier.

    Returns:
        Dictionary mapping model name to its imblearn Pipeline.
    """
    preprocessor = build_preprocessor()

    pipelines: dict[str, ImbPipeline] = {
        "LightGBM": ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=15,
                num_leaves=31,
                random_state=RANDOM_STATE,
                verbose=-1,
            )),
        ]),
        "XGBoost": ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                random_state=RANDOM_STATE,
                eval_metric="logloss",
            )),
        ]),
        "Random Forest": ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }
    return pipelines


def train_and_evaluate_all(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Train all candidate models and return a detailed benchmark comparison table.

    Args:
        x_train: Training features.
        x_test: Test features.
        y_train: Training labels (0/1).
        y_test: Test labels (0/1).

    Returns:
        Tuple of (results_df, details_dict).
    """
    pipelines = _build_candidate_pipelines()
    records: list[dict] = []
    details: dict[str, dict] = {}

    for name, pipeline in pipelines.items():
        logger.info("Training pipeline: %s ...", name)
        pipeline.fit(x_train, y_train)

        y_pred = pipeline.predict(x_test)
        y_proba = (
            pipeline.predict_proba(x_test)[:, 1]
            if hasattr(pipeline, "predict_proba")
            else None
        )

        acc = accuracy_score(y_test, y_pred)
        prec_1 = precision_score(y_test, y_pred, pos_label=1)
        rec_1 = recall_score(y_test, y_pred, pos_label=1)
        f1_1 = f1_score(y_test, y_pred, pos_label=1)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        roc_auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
        cm = confusion_matrix(y_test, y_pred)

        records.append({
            "Model": name,
            "Accuracy": round(float(acc), 4),
            "F1 (>50K)": round(float(f1_1), 4),
            "Recall (>50K)": round(float(rec_1), 4),
            "Precision (>50K)": round(float(prec_1), 4),
            "F1 (macro)": round(float(f1_macro), 4),
            "ROC-AUC": round(float(roc_auc), 4),
        })

        details[name] = {
            "pipeline": pipeline,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "confusion_matrix": cm,
        }

        logger.info(
            "%s -- Acc: %.4f | F1 (>50K): %.4f | ROC-AUC: %.4f",
            name,
            acc,
            f1_1,
            roc_auc,
        )

    results_df = (
        pd.DataFrame(records)
        .sort_values("F1 (>50K)", ascending=False)
        .reset_index(drop=True)
    )
    return results_df, details


def save_best_model(
    details: dict[str, dict],
    results_df: pd.DataFrame,
    output_dir: Path = MODELS_DIR,
) -> Path:
    """Serialize best-performing pipeline artifact to disk.

    Args:
        details: Output details dictionary.
        results_df: Metric comparison DataFrame.
        output_dir: Output directory path.

    Returns:
        Path to saved joblib file.
    """
    best_name: str = results_df.iloc[0]["Model"]
    best_pipeline = details[best_name]["pipeline"]

    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / "best_model.joblib"
    joblib.dump(best_pipeline, save_path)

    logger.info(
        "Best pipeline saved -- %s (F1 >50K: %.4f) -> %s",
        best_name,
        results_df.iloc[0]["F1 (>50K)"],
        save_path,
    )
    return save_path


def load_saved_model(save_path: Path = MODELS_DIR / "best_model.joblib"):
    """Load deserialized pipeline from disk.

    Args:
        save_path: Path to joblib file.

    Returns:
        Deserialized sklearn pipeline.
    """
    if not save_path.exists():
        raise FileNotFoundError(f"Model file not found: {save_path}. Run train.py first.")
    pipeline = joblib.load(save_path)
    logger.info("Model loaded from: %s", save_path)
    return pipeline
