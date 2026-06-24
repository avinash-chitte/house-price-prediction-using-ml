"""
train.py — Model Training Pipeline
====================================
Trains five regression models, evaluates each, generates visualizations,
and persists the best-performing model for deployment.
"""

import sys
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import load_data, clean_data, engineer_features, split_and_scale
from src.utils import (
    evaluate_model,
    save_model,
    plot_correlation_heatmap,
    plot_actual_vs_predicted,
    plot_feature_importance,
    plot_model_comparison,
    plot_residuals,
)

warnings.filterwarnings("ignore")


# ── Model Definitions ─────────────────────────────────────────────────────────
MODELS = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=7,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    ),
}


def train_all_models(data_path: str = "data/kc_house_data.csv"):
    """Train all models, evaluate, generate plots, and save the best model.

    Parameters
    ----------
    data_path : str
        Path to the raw dataset CSV.

    Returns
    -------
    list[dict]
        List of metric dictionaries for each model.
    """
    print("\n" + "═" * 60)
    print("  🚀  MODEL TRAINING PIPELINE")
    print("═" * 60)

    # ── 1. Preprocess ──────────────────────────────────────────────────────
    df_raw = load_data(data_path)
    df_clean = clean_data(df_raw)
    df_feat = engineer_features(df_clean)

    # Generate correlation heatmap before splitting
    plot_correlation_heatmap(df_feat, save_path="screenshots/correlation_heatmap.png")

    X_train, X_test, y_train, y_test, scaler, feature_names = split_and_scale(df_feat)

    # ── 2. Train & Evaluate ────────────────────────────────────────────────
    all_results = []
    best_r2 = -np.inf
    best_model = None
    best_name = ""

    for name, model in MODELS.items():
        print(f"\n🔄 Training: {name}")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        metrics = evaluate_model(y_test, y_pred, model_name=name)
        all_results.append(metrics)

        # Actual vs Predicted plot for every model
        safe_name = name.lower().replace(" ", "_")
        plot_actual_vs_predicted(
            y_test, y_pred, model_name=name,
            save_path=f"screenshots/{safe_name}_actual_vs_pred.png",
        )

        # Residual plots
        plot_residuals(
            y_test, y_pred, model_name=name,
            save_path=f"screenshots/{safe_name}_residuals.png",
        )

        # Feature importance (tree-based models only)
        if hasattr(model, "feature_importances_"):
            plot_feature_importance(
                model.feature_importances_,
                feature_names,
                model_name=name,
                save_path=f"screenshots/{safe_name}_feature_importance.png",
            )

        # Track best model
        if metrics["R2_Score"] > best_r2:
            best_r2 = metrics["R2_Score"]
            best_model = model
            best_name = name

    # ── 3. Comparison & Persistence ────────────────────────────────────────
    print("\n" + "═" * 60)
    print("  📊  MODEL COMPARISON RESULTS")
    print("═" * 60)

    results_df = pd.DataFrame(all_results).sort_values("R2_Score", ascending=False)
    print(f"\n{results_df.to_string(index=False)}")

    plot_model_comparison(all_results, save_path="screenshots/model_comparison.png")

    # Save best model
    save_model(best_model, "models/best_model.pkl")
    print(f"\n🏆 Best Model: {best_name} (R² = {best_r2:.4f})")
    print("═" * 60 + "\n")

    return all_results


if __name__ == "__main__":
    train_all_models()
