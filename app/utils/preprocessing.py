"""Data preprocessing utilities for K-Means customer segmentation."""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def clean_dataset(df: pd.DataFrame, selected_features: List[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove duplicate rows and handle missing values in selected numeric features.

    Returns (cleaned_df, cleaning_report).
    """
    cleaned = df.copy()
    initial_rows = len(cleaned)

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)

    missing_filled = 0
    for col in selected_features:
        null_count = int(cleaned[col].isnull().sum())
        if null_count > 0:
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
            missing_filled += null_count

    report = {
        "initial_rows": initial_rows,
        "final_rows": len(cleaned),
        "duplicates_removed": duplicates_removed,
        "missing_filled": missing_filled,
    }
    return cleaned, report


def scale_features(
    df: pd.DataFrame, selected_features: List[str]
) -> Tuple[np.ndarray, StandardScaler, pd.DataFrame]:
    """Fit a StandardScaler on selected numeric features and return scaled array & DataFrame."""
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[selected_features])
    scaled_df = pd.DataFrame(scaled_array, columns=selected_features, index=df.index)
    return scaled_array, scaler, scaled_df
