"""
predict.py — Prediction Interface
===================================
Load a trained model and make predictions on new data.
"""

import sys
import os
import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import engineer_features, DROP_COLUMNS


def load_artifacts(model_path: str = "models/best_model.pkl", scaler_path: str = "models/scaler.pkl"):
    """Load the trained model and scaler from disk.

    Parameters
    ----------
    model_path : str
        Path to the saved model.
    scaler_path : str
        Path to the saved scaler.

    Returns
    -------
    tuple
        (model, scaler)
    """
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    print("✅ Model and scaler loaded successfully")
    return model, scaler


def predict_single(features: dict, model=None, scaler=None):
    """Predict the price for a single house.

    Parameters
    ----------
    features : dict
        Dictionary of feature values (raw input).
    model : estimator, optional
        Pre-loaded model. If None, loads from default path.
    scaler : StandardScaler, optional
        Pre-loaded scaler. If None, loads from default path.

    Returns
    -------
    float
        Predicted house price.
    """
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    df = pd.DataFrame([features])

    # Drop irrelevant columns if present
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    # Apply feature engineering
    df = engineer_features(df)

    # Scale
    X = scaler.transform(df)

    # Predict
    prediction = model.predict(X)[0]
    return prediction


def predict_batch(df: pd.DataFrame, model=None, scaler=None) -> np.ndarray:
    """Predict prices for a batch of houses.

    Parameters
    ----------
    df : pd.DataFrame
        Dataframe of raw features.
    model : estimator, optional
        Pre-loaded model.
    scaler : StandardScaler, optional
        Pre-loaded scaler.

    Returns
    -------
    np.ndarray
        Array of predicted prices.
    """
    if model is None or scaler is None:
        model, scaler = load_artifacts()

    df = df.copy()

    # Drop irrelevant columns if present
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True, errors="ignore")

    # Drop target if present
    if "price" in df.columns:
        df.drop(columns=["price"], inplace=True)

    # Apply feature engineering
    df = engineer_features(df)

    # Scale
    X = scaler.transform(df)

    # Predict
    predictions = model.predict(X)
    print(f"✅ Batch prediction complete — {len(predictions):,} predictions generated")
    return predictions


# ── CLI Demo ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Example: predict price for a sample house
    sample_house = {
        "bedrooms": 3,
        "bathrooms": 2.25,
        "sqft_living": 2080,
        "sqft_lot": 7470,
        "floors": 1.0,
        "waterfront": 0,
        "view": 0,
        "condition": 3,
        "grade": 8,
        "sqft_above": 2080,
        "sqft_basement": 0,
        "yr_built": 1987,
        "yr_renovated": 0,
        "zipcode": 98058,
        "lat": 47.4388,
        "long": -122.162,
        "sqft_living15": 1820,
        "sqft_lot15": 7308,
    }

    price = predict_single(sample_house)
    print(f"\n🏠 Predicted Price: ${price:,.2f}")
