"""
utils.py — Utility Functions
=============================
Shared helpers for visualization, evaluation metrics, and model persistence.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os


# ── Plotting Theme ─────────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
COLORS = {
    "primary": "#4361ee",
    "secondary": "#3a0ca3",
    "accent": "#f72585",
    "success": "#06d6a0",
    "warning": "#ffd166",
}


# ── Evaluation ─────────────────────────────────────────────────────────────────
def evaluate_model(y_true, y_pred, model_name: str = "Model") -> dict:
    """Compute regression metrics and print a formatted summary.

    Parameters
    ----------
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted target values.
    model_name : str
        Display name for the model.

    Returns
    -------
    dict
        Dictionary containing MAE, RMSE, R² and MAPE.
    """
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    metrics = {
        "Model": model_name,
        "MAE": round(mae, 2),
        "RMSE": round(rmse, 2),
        "R2_Score": round(r2, 4),
        "MAPE": round(mape, 2),
    }

    print(f"\n{'─' * 45}")
    print(f"  📊  {model_name} — Evaluation Metrics")
    print(f"{'─' * 45}")
    print(f"  MAE      : ${mae:>12,.2f}")
    print(f"  RMSE     : ${rmse:>12,.2f}")
    print(f"  R² Score :  {r2:>11.4f}")
    print(f"  MAPE     :  {mape:>10.2f}%")
    print(f"{'─' * 45}\n")

    return metrics


# ── Visualizations ─────────────────────────────────────────────────────────────
def plot_correlation_heatmap(df: pd.DataFrame, save_path: str = None):
    """Generate a correlation heatmap for the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe with numeric features.
    save_path : str, optional
        If provided, save the figure to this path.
    """
    plt.figure(figsize=(16, 12))
    corr = df.select_dtypes(include=[np.number]).corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=20)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Heatmap saved → {save_path}")
    plt.close()


def plot_actual_vs_predicted(
    y_true, y_pred, model_name: str = "Model", save_path: str = None
):
    """Scatter plot of actual vs predicted values with a 45° reference line.

    Parameters
    ----------
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Title label.
    save_path : str, optional
        If provided, save the figure to this path.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_true, y_pred, alpha=0.35, s=15, color=COLORS["primary"], edgecolors="none")

    # Reference line
    lims = [
        min(min(y_true), min(y_pred)),
        max(max(y_true), max(y_pred)),
    ]
    ax.plot(lims, lims, "--", color=COLORS["accent"], linewidth=2, label="Perfect Prediction")

    ax.set_xlabel("Actual Price ($)", fontsize=13)
    ax.set_ylabel("Predicted Price ($)", fontsize=13)
    ax.set_title(f"{model_name} — Actual vs Predicted", fontsize=15, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Actual-vs-Predicted plot saved → {save_path}")
    plt.close()


def plot_feature_importance(
    importances, feature_names, model_name: str = "Model", top_n: int = 15, save_path: str = None
):
    """Horizontal bar chart of the top-N most important features.

    Parameters
    ----------
    importances : array-like
        Feature importance values.
    feature_names : list[str]
        Feature names corresponding to the importances.
    model_name : str
        Title label.
    top_n : int
        Number of features to display.
    save_path : str, optional
        If provided, save the figure to this path.
    """
    indices = np.argsort(importances)[-top_n:]
    sorted_names = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 8))
    bars = ax.barh(range(len(sorted_names)), sorted_importances, color=COLORS["primary"], edgecolor="white")

    # Highlight the top bar
    bars[-1].set_color(COLORS["accent"])

    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=11)
    ax.set_xlabel("Importance Score", fontsize=13)
    ax.set_title(f"{model_name} — Top {top_n} Feature Importances", fontsize=15, fontweight="bold")
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Feature importance plot saved → {save_path}")
    plt.close()


def plot_model_comparison(results: list[dict], save_path: str = None):
    """Bar chart comparing R² scores across all trained models.

    Parameters
    ----------
    results : list[dict]
        List of metric dictionaries (output of `evaluate_model`).
    save_path : str, optional
        If provided, save the figure to this path.
    """
    df = pd.DataFrame(results).sort_values("R2_Score", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [COLORS["primary"]] * len(df)
    colors[-1] = COLORS["accent"]  # Highlight the best model

    ax.barh(df["Model"], df["R2_Score"], color=colors, edgecolor="white", height=0.6)

    for i, (val, model) in enumerate(zip(df["R2_Score"], df["Model"])):
        ax.text(val + 0.005, i, f"{val:.4f}", va="center", fontsize=11, fontweight="bold")

    ax.set_xlabel("R² Score", fontsize=13)
    ax.set_title("Model Performance Comparison", fontsize=15, fontweight="bold")
    ax.set_xlim(0, 1.05)
    ax.grid(True, axis="x", alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Model comparison chart saved → {save_path}")
    plt.close()


def plot_residuals(y_true, y_pred, model_name: str = "Model", save_path: str = None):
    """Residual distribution plot.

    Parameters
    ----------
    y_true : array-like
        Actual target values.
    y_pred : array-like
        Predicted values.
    model_name : str
        Title label.
    save_path : str, optional
        If provided, save the figure to this path.
    """
    residuals = np.array(y_true) - np.array(y_pred)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs Predicted
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=10, color=COLORS["primary"])
    axes[0].axhline(y=0, color=COLORS["accent"], linestyle="--", linewidth=1.5)
    axes[0].set_xlabel("Predicted Price ($)")
    axes[0].set_ylabel("Residual ($)")
    axes[0].set_title(f"{model_name} — Residuals vs Predicted")
    axes[0].grid(True, alpha=0.3)

    # Residual Distribution
    axes[1].hist(residuals, bins=50, color=COLORS["primary"], edgecolor="white", alpha=0.8)
    axes[1].axvline(x=0, color=COLORS["accent"], linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual ($)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"{model_name} — Residual Distribution")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✅ Residual plots saved → {save_path}")
    plt.close()


# ── Model I/O ──────────────────────────────────────────────────────────────────
def save_model(model, filepath: str):
    """Persist a trained model to disk.

    Parameters
    ----------
    model : estimator
        Trained scikit-learn or XGBoost model.
    filepath : str
        Destination path.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"✅ Model saved → {filepath}")


def load_model(filepath: str):
    """Load a persisted model from disk.

    Parameters
    ----------
    filepath : str
        Path to the saved model file.

    Returns
    -------
    estimator
        The loaded model.
    """
    model = joblib.load(filepath)
    print(f"✅ Model loaded ← {filepath}")
    return model
