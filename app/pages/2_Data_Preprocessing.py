"""Page 2: Data Preprocessing & Feature Scaling."""

import sys
from pathlib import Path
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.data_loader import get_candidate_clustering_features, load_default_dataset  # noqa: E402
from utils.preprocessing import clean_dataset, scale_features  # noqa: E402

st.set_page_config(
    page_title="Data Preprocessing | Customer Segmentation",
    page_icon="⚙️",
    layout="wide",
)

if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = load_default_dataset()
    st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"

df = st.session_state["raw_df"]
candidate_features = get_candidate_clustering_features(df)

st.title("⚙️ 2. Data Preprocessing & Feature Scaling")
st.markdown(
    """
    Before applying K-Means clustering, we prepare the data so that distance calculations
    are mathematically fair and meaningful.
    """
)

with st.expander("📘 Why these preprocessing steps matter (Viva Guide)", expanded=False):
    st.markdown(
        """
        1. **Excluding `CustomerID`:** `CustomerID` is a sequential identifier (1 to 200), not a behavioral attribute. Including it would distort distances without adding business meaning.
        2. **Keeping `Gender` for Profiling:** K-Means relies on Euclidean distance. Binary/one-hot encoding `Gender` alongside continuous income and spending scores can skew distances, so we reserve `Gender` for post-clustering segment profiling.
        3. **Handling Missing Values & Duplicates:** Missing values are imputed with the column median (if any exist) and exact duplicate rows are removed so repeated records do not bias centroids.
        4. **Feature Scaling (`StandardScaler`):** K-Means measures Euclidean distance between points. Without scaling, a feature with a larger numeric range (e.g., Annual Income 15–137 vs. Age 18–70) would dominate the distance calculation. `StandardScaler` transforms each feature to **mean = 0** and **standard deviation = 1**:
           $$z = \\frac{x - \\mu}{\\sigma}$$
        """
    )

default_selection = [
    f for f in ["Annual Income (k$)", "Spending Score (1-100)"] if f in candidate_features
]
if len(default_selection) < 2:
    default_selection = candidate_features[:2]

selected_features = st.multiselect(
    "Select numeric features for K-Means clustering (minimum 2):",
    options=candidate_features,
    default=st.session_state.get("selected_features", default_selection),
)

if len(selected_features) < 2:
    st.error("Please select at least 2 numeric features to proceed with clustering.")
    st.stop()

cleaned_df, clean_report = clean_dataset(df, selected_features)
scaled_array, scaler, scaled_df = scale_features(cleaned_df, selected_features)

# Persist in session_state
st.session_state["cleaned_df"] = cleaned_df
st.session_state["selected_features"] = selected_features
st.session_state["scaled_data"] = scaled_array
st.session_state["scaler"] = scaler
st.session_state["scaled_df"] = scaled_df

st.subheader("Data Cleaning Summary")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Original Rows", clean_report["initial_rows"])
c2.metric("Final Rows", clean_report["final_rows"])
c3.metric("Duplicates Removed", clean_report["duplicates_removed"])
c4.metric("Missing Values Filled", clean_report["missing_filled"])

st.divider()
st.subheader("Before vs. After StandardScaler")

left, right = st.columns(2)
with left:
    st.markdown("**Original Selected Features (First 10 Rows)**")
    st.dataframe(cleaned_df[selected_features].head(10), use_container_width=True)
    st.caption("Mean & Std before scaling:")
    st.dataframe(
        cleaned_df[selected_features].agg(["mean", "std"]).round(3),
        use_container_width=True,
    )

with right:
    st.markdown("**Standardized Features (`StandardScaler`, First 10 Rows)**")
    st.dataframe(scaled_df.head(10).round(4), use_container_width=True)
    st.caption("Mean & Std after scaling (mean ≈ 0.0, std ≈ 1.0):")
    st.dataframe(scaled_df.agg(["mean", "std"]).round(3), use_container_width=True)

st.success(
    f"Preprocessing complete! {len(selected_features)} features standardized and ready for **3. Clustering Analysis**."
)
