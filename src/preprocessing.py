"""
preprocessing.py — Data Preprocessing Pipeline
================================================
Handles data loading, cleaning, feature engineering, and train-test splitting
for the King County house price dataset.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib
import os


# ── Configuration ──────────────────────────────────────────────────────────────
TARGET_COLUMN = "price"
DROP_COLUMNS = ["id", "date"]
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_data(filepath: str) -> pd.DataFrame:
    """Load the raw dataset from a CSV file.

    Parameters
    ----------
    filepath : str
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe.
    """
    df = pd.read_csv(filepath)
    print(f"✅ Dataset loaded — {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset: drop irrelevant columns, handle missing values,
    remove outliers, and convert data types.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe.
    """
    df = df.copy()

    # Drop irrelevant columns
    cols_to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)

    # Handle missing values
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].median(), inplace=True)

    # Remove extreme outliers using IQR on price
    if TARGET_COLUMN in df.columns:
        Q1 = df[TARGET_COLUMN].quantile(0.01)
        Q3 = df[TARGET_COLUMN].quantile(0.99)
        df = df[(df[TARGET_COLUMN] >= Q1) & (df[TARGET_COLUMN] <= Q3)]

    print(f"✅ Data cleaned — {df.shape[0]:,} rows retained")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create new features from existing columns to improve model performance.

    Engineered Features
    -------------------
    - `house_age`       : Years since the house was built
    - `renovated`       : Binary flag — was the house ever renovated?
    - `total_area`      : Sum of living area and lot area
    - `living_lot_ratio`: Ratio of living area to lot size
    - `price_per_sqft`  : Price per square foot of living area (training only)

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe.

    Returns
    -------
    pd.DataFrame
        Feature-engineered dataframe.
    """
    df = df.copy()

    # House age
    current_year = 2026
    if "yr_built" in df.columns:
        df["house_age"] = current_year - df["yr_built"]

    # Renovation flag
    if "yr_renovated" in df.columns:
        df["renovated"] = (df["yr_renovated"] > 0).astype(int)

    # Total area
    if "sqft_living" in df.columns and "sqft_lot" in df.columns:
        df["total_area"] = df["sqft_living"] + df["sqft_lot"]

    # Living-to-lot ratio (avoid division by zero)
    if "sqft_living" in df.columns and "sqft_lot" in df.columns:
        df["living_lot_ratio"] = df["sqft_living"] / df["sqft_lot"].replace(0, 1)

    # Bedroom-bathroom interaction
    if "bedrooms" in df.columns and "bathrooms" in df.columns:
        df["bed_bath_ratio"] = df["bedrooms"] / df["bathrooms"].replace(0, 1)

    # Floor area per bedroom
    if "sqft_living" in df.columns and "bedrooms" in df.columns:
        df["sqft_per_bedroom"] = df["sqft_living"] / df["bedrooms"].replace(0, 1)

    print(f"✅ Feature engineering complete — {df.shape[1]} total features")
    return df


def split_and_scale(
    df: pd.DataFrame,
    target: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    save_scaler: bool = True,
    scaler_path: str = "models/scaler.pkl",
):
    """Split data into train/test sets and apply standard scaling.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed dataframe.
    target : str
        Name of the target column.
    test_size : float
        Fraction of data reserved for testing.
    random_state : int
        Seed for reproducibility.
    save_scaler : bool
        Whether to persist the fitted scaler.
    scaler_path : str
        File path for the saved scaler object.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    X = df.drop(columns=[target])
    y = df[target]
    feature_names = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if save_scaler:
        os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
        joblib.dump(scaler, scaler_path)
        print(f"✅ Scaler saved → {scaler_path}")

    print(
        f"✅ Split complete — Train: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}"
    )
    return X_train, X_test, y_train, y_test, scaler, feature_names


# ── Convenience Pipeline ──────────────────────────────────────────────────────
def run_preprocessing_pipeline(filepath: str):
    """Execute the full preprocessing pipeline end-to-end.

    Parameters
    ----------
    filepath : str
        Path to the raw CSV dataset.

    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test, scaler, feature_names)
    """
    print("\n" + "═" * 60)
    print("  🔧  DATA PREPROCESSING PIPELINE")
    print("═" * 60 + "\n")

    df = load_data(filepath)
    df = clean_data(df)
    df = engineer_features(df)
    result = split_and_scale(df)

    print("\n✅ Preprocessing pipeline complete.\n")
    return result


if __name__ == "__main__":
    run_preprocessing_pipeline("data/kc_house_data.csv")
