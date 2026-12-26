"""Data loading, validation, and exploratory summary utilities."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

# Resolve project root reliably regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "Mall_Customers.csv"

EXPECTED_COLUMNS = [
    "CustomerID",
    "Gender",
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)",
]


def load_default_dataset(path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the default Mall Customers dataset from disk."""
    if not path.exists():
        raise FileNotFoundError(
            f"Default dataset not found at '{path}'. "
            "Please place Mall_Customers.csv in the data/ directory."
        )
    return pd.read_csv(path)


def validate_uploaded_csv(uploaded_file: Any) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Validate and load a user-uploaded CSV file.

    Returns (dataframe, error_message). If valid, error_message is None.
    """
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return None, f"Could not parse CSV file: {exc}"

    if df.empty:
        return None, "The uploaded CSV file is empty."

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    if len(numeric_cols) < 2:
        return (
            None,
            "The uploaded CSV must contain at least 2 numeric columns for clustering.",
        )

    return df, None


def get_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return structural and quality metrics for a DataFrame."""
    missing_counts = df.isnull().sum()
    dtypes_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(t) for t in df.dtypes],
            "Non-Null Count": df.notnull().sum().values,
            "Missing Values": missing_counts.values,
            "Unique Values": [df[col].nunique() for col in df.columns],
        }
    )
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_count": int(df.duplicated().sum()),
        "total_missing": int(missing_counts.sum()),
        "dtypes_table": dtypes_df,
        "numeric_columns": df.select_dtypes(include="number").columns.tolist(),
        "categorical_columns": df.select_dtypes(exclude="number").columns.tolist(),
    }


def get_candidate_clustering_features(df: pd.DataFrame) -> List[str]:
    """Return numeric columns suitable for clustering (excluding ID columns)."""
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    return [
        col
        for col in numeric_cols
        if col.lower() not in {"customerid", "customer_id", "id"}
    ]
