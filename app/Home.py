"""Home page for the Customer Segmentation Using K-Means Clustering application."""

import sys
from pathlib import Path
import streamlit as st

# Ensure app/ is on sys.path for reliable imports across local and cloud environments
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.data_loader import load_default_dataset, validate_uploaded_csv  # noqa: E402

st.set_page_config(
    page_title="Customer Segmentation | K-Means Clustering",
    page_icon="🛍️",
    layout="wide",
)


def init_session_state() -> None:
    """Initialize shared session state variables if not already present."""
    if "raw_df" not in st.session_state:
        st.session_state["raw_df"] = load_default_dataset()
        st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"


init_session_state()

st.title("🛍️ Customer Segmentation Using K-Means Clustering")
st.markdown(
    """
    Welcome to the interactive **Customer Segmentation** data mining application.
    This dashboard demonstrates how **unsupervised machine learning (K-Means Clustering)**
    groups retail customers into distinct, actionable segments based on their purchasing
    behavior and demographics.
    """
)

st.divider()

col1, col2 = st.columns([3, 2])

with col1:
    st.subheader("🎯 Project Objectives")
    st.markdown(
        """
        - **Explore & Understand:** Inspect customer demographics, income, and spending patterns.
        - **Preprocess Cleanly:** Exclude identifier columns (`CustomerID`), handle missing/duplicate data, and standardize features with `StandardScaler`.
        - **Determine Optimal $K$:** Evaluate candidate cluster counts using the **Elbow Method (WCSS / Inertia)** and **Silhouette Score**.
        - **Train & Visualize:** Fit a reproducible K-Means model (`random_state=42`) and inspect interactive 2D/3D cluster plots with centroids.
        - **Derive Business Insights:** Profile each customer segment and download the labeled dataset for targeted marketing.
        """
    )

    st.subheader("🧭 Navigation Guide")
    st.markdown(
        """
        Use the **left sidebar** to move step-by-step through the data mining pipeline:
        1. **Data Exploration** — Preview the dataset, check data quality, and inspect distributions.
        2. **Data Preprocessing** — Select clustering features and apply `StandardScaler`.
        3. **Clustering Analysis** — Compare $K$ values via Elbow & Silhouette, train K-Means, and save the model.
        4. **Cluster Insights** — Analyze segment profiles, business strategies, and export results.
        """
    )

with col2:
    st.subheader("📊 Dataset Information")
    df = st.session_state["raw_df"]
    st.info(f"**Active Dataset:** `{st.session_state['dataset_source']}`")
    m1, m2 = st.columns(2)
    m1.metric("Total Customers", df.shape[0])
    m2.metric("Total Features", df.shape[1])

    st.markdown(
        """
        **Expected Mall Customers Columns:**
        - `CustomerID`: Unique customer identifier *(excluded from clustering)*
        - `Gender`: Male / Female *(used for profiling)*
        - `Age`: Customer age in years
        - `Annual Income (k$)`: Annual income in thousands of dollars
        - `Spending Score (1-100)`: Mall-assigned score based on spending behavior
        """
    )

    st.subheader("🛠️ Technology Stack")
    st.markdown(
        """
        - **App Framework:** Streamlit
        - **Data & Math:** Pandas, NumPy
        - **Machine Learning:** Scikit-learn (`KMeans`, `StandardScaler`, `silhouette_score`)
        - **Visualizations:** Plotly, Matplotlib, Seaborn
        - **Persistence:** Joblib
        """
    )

st.divider()

with st.expander("📁 Optional: Upload a Custom Customer CSV"):
    uploaded = st.file_uploader(
        "Upload a CSV file (must contain at least 2 numeric columns)",
        type=["csv"],
    )
    if uploaded is not None:
        custom_df, error_msg = validate_uploaded_csv(uploaded)
        if error_msg:
            st.error(error_msg)
        else:
            st.session_state["raw_df"] = custom_df
            st.session_state["dataset_source"] = f"Uploaded: {uploaded.name}"
            # Reset downstream state when dataset changes
            for key in ["scaled_data", "scaler", "selected_features", "kmeans_model", "clustered_df"]:
                st.session_state.pop(key, None)
            st.success(f"Loaded `{uploaded.name}` ({custom_df.shape[0]} rows, {custom_df.shape[1]} columns).")

    if st.button("Reset to Default Mall_Customers.csv"):
        st.session_state["raw_df"] = load_default_dataset()
        st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"
        for key in ["scaled_data", "scaler", "selected_features", "kmeans_model", "clustered_df"]:
            st.session_state.pop(key, None)
        st.rerun()
