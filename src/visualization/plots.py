"""Visualization module for Census Income ML evaluation and feature importances."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

from src.config import FIGURE_DPI, FIGURES_DIR, TARGET_MAP_INV

logger = logging.getLogger(__name__)

# Aesthetic styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({
    "figure.dpi": FIGURE_DPI,
    "savefig.bbox": "tight",
    "font.size": 11,
})


def _save_fig(fig: plt.Figure, filename: str, output_dir: Path = FIGURES_DIR) -> Path:
    """Save matplotlib figure to disk.

    Args:
        fig: Figure instance.
        filename: Target filename.
        output_dir: Output directory.

    Returns:
        Path to saved file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    logger.info("Figure saved: %s", path)
    return path


def plot_target_distribution(y: pd.Series) -> Path:
    """Plot bar chart of target income distribution (<=50K vs >50K).

    Args:
        y: Target series.

    Returns:
        Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = y.value_counts()
    labels = [TARGET_MAP_INV[idx] for idx in counts.index]
    colors = ["#3498db", "#e74c3c"]

    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=1.2)
    ax.set_title("Class Distribution -- Income Levels", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 300,
            f"{int(height):,} ({height/len(y)*100:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    fig.tight_layout()
    return _save_fig(fig, "target_distribution.png")


def plot_confusion_matrices(details: dict[str, dict]) -> Path:
    """Plot side-by-side confusion matrices for evaluated models.

    Args:
        details: Details dictionary from trainer.

    Returns:
        Path to saved figure.
    """
    model_names = list(details.keys())
    n_models = len(model_names)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 4.5))
    if n_models == 1:
        axes = [axes]

    labels = ["<=50K", ">50K"]
    for idx, name in enumerate(model_names):
        cm = details[name]["confusion_matrix"]
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            ax=axes[idx],
            cbar=False,
        )
        axes[idx].set_title(name, fontsize=12, fontweight="bold")
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    fig.suptitle("Confusion Matrices -- Model Comparison", fontsize=15, fontweight="bold", y=1.03)
    fig.tight_layout()
    return _save_fig(fig, "confusion_matrices.png")


def plot_roc_curves(details: dict[str, dict], y_test: pd.Series) -> Path:
    """Plot overlay ROC-AUC curves for all candidate models.

    Args:
        details: Details dictionary from trainer.
        y_test: Ground truth binary target.

    Returns:
        Path to saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = ["#e74c3c", "#2ecc71", "#9b59b6"]
    for idx, (name, d) in enumerate(details.items()):
        if d["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, d["y_proba"])
            color = colors[idx % len(colors)]
            ax.plot(
                fpr,
                tpr,
                lw=2,
                color=color,
                label=f"{name}",
            )

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random Guess")
    ax.set_title("ROC-AUC Curves -- Model Comparison", fontsize=14, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right")

    fig.tight_layout()
    return _save_fig(fig, "roc_auc_curves.png")


def plot_feature_importance(pipeline, top_k: int = 15) -> Path:
    """Plot top-K feature importances from a trained pipeline.

    Args:
        pipeline: Trained imblearn/sklearn Pipeline with ColumnTransformer + Classifier.
        top_k: Number of top features to plot.

    Returns:
        Path to saved figure.
    """
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["clf"]

        feature_names = preprocessor.get_feature_names_out()
        importances = getattr(clf, "feature_importances_", None)

        if importances is None:
            return FIGURES_DIR / "feature_importance.png"

        df_imp = (
            pd.DataFrame({"Feature": feature_names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(top_k)
        )

        # Clean feature names string (remove 'num__', 'cat__')
        df_imp["Feature"] = df_imp["Feature"].str.replace("num__", "").str.replace("cat__", "")

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            x="Importance",
            y="Feature",
            data=df_imp,
            palette="viridis",
            ax=ax,
        )
        ax.set_title(f"Top {top_k} Feature Importances", fontsize=14, fontweight="bold")
        ax.set_xlabel("Importance Weight")
        ax.set_ylabel("")

        fig.tight_layout()
        return _save_fig(fig, "feature_importance.png")
    except Exception as e:
        logger.warning("Could not plot feature importances: %s", e)
        return FIGURES_DIR / "feature_importance.png"
