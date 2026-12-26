"""K-Means clustering, evaluation metrics, and Joblib persistence utilities."""

from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "kmeans_bundle.joblib"


def evaluate_k_range(
    scaled_data: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
    random_state: int = 42,
) -> Tuple[List[int], List[float], List[float]]:
    """Compute WCSS (inertia) and Silhouette Score for K in [k_min, k_max]."""
    max_possible_k = min(k_max, len(scaled_data) - 1)
    k_values = list(range(k_min, max_possible_k + 1))
    inertias: List[float] = []
    silhouettes: List[float] = []

    for k in k_values:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled_data)
        inertias.append(float(model.inertia_))
        silhouettes.append(float(silhouette_score(scaled_data, labels)))

    return k_values, inertias, silhouettes


def train_kmeans(
    scaled_data: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> Tuple[KMeans, np.ndarray, float, float]:
    """Fit K-Means and return (model, labels, inertia, silhouette_score)."""
    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=random_state,
    )
    labels = model.fit_predict(scaled_data)
    inertia = float(model.inertia_)
    sil_score = float(silhouette_score(scaled_data, labels))
    return model, labels, inertia, sil_score


def get_centroids_in_original_scale(model: KMeans, scaler: StandardScaler) -> np.ndarray:
    """Inverse-transform standardized cluster centroids back to original feature units."""
    return scaler.inverse_transform(model.cluster_centers_)


def save_clustering_bundle(
    model: KMeans,
    scaler: StandardScaler,
    feature_names: List[str],
    n_clusters: int,
    random_state: int,
    inertia: float,
    sil_score: float,
    path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Save the trained K-Means model, fitted scaler, and configuration via Joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle: Dict[str, Any] = {
        "model": model,
        "scaler": scaler,
        "feature_names": feature_names,
        "n_clusters": n_clusters,
        "random_state": random_state,
        "inertia": inertia,
        "silhouette_score": sil_score,
    }
    joblib.dump(bundle, path)
    return path


def load_clustering_bundle(path: Path = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Load a saved K-Means clustering bundle from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Saved model bundle not found at '{path}'.")
    return joblib.load(path)


def predict_with_bundle(bundle: Dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    """Predict cluster labels on a DataFrame using a saved model + scaler bundle."""
    features = bundle["feature_names"]
    scaled = bundle["scaler"].transform(df[features])
    return bundle["model"].predict(scaled)
