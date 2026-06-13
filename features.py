"""
features.py
Feature engineering pipeline for OptiPrice.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
from pathlib import Path

CATEGORICAL_COLS = ["category", "region"]
FEATURE_COLS = [
    "month", "day_of_week", "week_of_year", "is_weekend",
    "base_price", "listed_price", "price_ratio",
    "category_demand_base", "region_mult",
    "category_enc", "region_enc"
]

def engineer_features(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    """
    Apply feature engineering to raw dataframe.
    Returns (X, y, encoders)
    """
    df = df.copy()

    # Price ratio — key demand signal
    df["price_ratio"] = df["listed_price"] / df["base_price"]

    # Encode categoricals
    if encoders is None:
        encoders = {}

    for col in CATEGORICAL_COLS:
        enc_col = f"{col}_enc"
        if fit:
            le = LabelEncoder()
            df[enc_col] = le.fit_transform(df[col])
            encoders[col] = le
        else:
            le = encoders[col]
            df[enc_col] = le.transform(df[col])

    X = df[FEATURE_COLS]
    y = df["demand"]

    return X, y, encoders


def save_encoders(encoders: dict, path: str = "models/encoders.pkl"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoders, path)
    print(f"Encoders saved to {path}")


def load_encoders(path: str = "models/encoders.pkl") -> dict:
    return joblib.load(path)