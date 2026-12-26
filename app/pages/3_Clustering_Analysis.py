"""Page 3: K-Means Clustering Analysis, Elbow Method, and Silhouette Score."""

import sys
from pathlib import Path
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.clustering import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    evaluate_k_range,
    get_centroids_in_original_scale,
    save_clustering_bundle,
    train_kmeans,
)
from utils.data_loader import get_candidate_clustering_features, load_default_dataset  # noqa: E402
from utils.preprocessing import clean_dataset, scale_features  # noqa: E402
from utils.visualizations import (  # noqa: E402
    plot_clusters_2d,
    plot_clusters_3d,
    plot_elbow_curve,
    plot_silhouette_scores,
)

st.set_page_config(
    page_title="Clustering Analysis | Customer Segmentation",
    page_icon="📊",
    layout="wide",
)

# Ensure preprocessing state exists even if user navigates directly to this page
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = load_default_dataset()
    st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"

if "scaled_data" not in st.session_state:
    df_raw = st.session_state["raw_df"]
    candidates = get_candidate_clustering_features(df_raw)
    defaults = [f for f in ["Annual Income (k$)", "Spending Score (1-100)"] if f in candidates]
    if len(defaults) < 2:
        defaults = candidates[:2]
    cleaned_df, _ = clean_dataset(df_raw, defaults)
    scaled_array, scaler, scaled_df = scale_features(cleaned_df, defaults)
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["selected_features"] = defaults
    st.session_state["scaled_data"] = scaled_array
    st.session_state["scaler"] = scaler
    st.session_state["scaled_df"] = scaled_df

cleaned_df = st.session_state["cleaned_df"]
selected_features = st.session_state["selected_features"]
scaled_data = st.session_state["scaled_data"]
scaler = st.session_state["scaler"]

st.title("📊 3. K-Means Clustering Analysis")
st.info(f"**Active Clustering Features:** {', '.join(selected_features)}")

with st.expander("📘 How K-Means & Evaluation Metrics Work (Viva Guide)", expanded=False):
    st.markdown(
        """
        - **K-Means Algorithm:** Partitions data into $K$ clusters by iteratively assigning each point to its nearest centroid (using Euclidean distance) and updating each centroid to the mean of its assigned points until convergence.
        - **Inertia (WCSS):** Within-Cluster Sum of Squares measures how tightly points are grouped around their centroids. Lower inertia means tighter clusters, but inertia always decreases as $K$ increases.
        - **Elbow Method:** Plots WCSS vs. $K$. The "elbow" is the point where adding more clusters yields diminishing reductions in inertia.
        - **Silhouette Score:** Ranges from **-1 to +1**, measuring how similar a point is to its own cluster compared to the nearest neighboring cluster. Higher values indicate better-separated, cohesive clusters.
        - **Choosing $K$ (Trade-offs):** If $K$ is **too small**, distinct customer groups are merged together. If $K$ is **too large**, natural segments are fragmented into tiny, less actionable groups. Always balance Elbow, Silhouette Score, and business interpretability.
        """
    )

# --- Sidebar / Controls ---
st.subheader("Step 1: Compare Candidate Values of K")
ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 1, 1])
with ctrl_col1:
    k_range = st.slider("Range of K to evaluate", min_value=2, max_value=12, value=(2, 10))
with ctrl_col2:
    selected_k = st.number_input(
        "Select Number of Clusters (K)",
        min_value=2,
        max_value=min(12, len(cleaned_df) - 1),
        value=int(st.session_state.get("selected_k", 5)),
        step=1,
    )
with ctrl_col3:
    random_state = st.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)

k_values, inertias, silhouettes = evaluate_k_range(
    scaled_data, k_min=k_range[0], k_max=k_range[1], random_state=int(random_state)
)

eval_col1, eval_col2 = st.columns(2)
with eval_col1:
    st.plotly_chart(plot_elbow_curve(k_values, inertias, int(selected_k)), use_container_width=True)
with eval_col2:
    st.plotly_chart(
        plot_silhouette_scores(k_values, silhouettes, int(selected_k)), use_container_width=True
    )

with st.expander("View WCSS & Silhouette Score Table"):
    metrics_table = pd.DataFrame(
        {
            "K": k_values,
            "WCSS (Inertia)": [round(x, 2) for x in inertias],
            "Silhouette Score": [round(s, 4) for s in silhouettes],
        }
    )
    st.dataframe(metrics_table, use_container_width=True, hide_index=True)

st.divider()
st.subheader(f"Step 2: Train K-Means Model (K = {int(selected_k)})")

model, labels, final_inertia, final_silhouette = train_kmeans(
    scaled_data, n_clusters=int(selected_k), random_state=int(random_state)
)
centroids_orig = get_centroids_in_original_scale(model, scaler)

clustered_df = cleaned_df.copy()
clustered_df["Cluster"] = labels

st.session_state["kmeans_model"] = model
st.session_state["clustered_df"] = clustered_df
st.session_state["centroids_orig"] = centroids_orig
st.session_state["selected_k"] = int(selected_k)
st.session_state["random_state"] = int(random_state)
st.session_state["final_inertia"] = final_inertia
st.session_state["final_silhouette"] = final_silhouette

m1, m2, m3 = st.columns(3)
m1.metric("Selected K", int(selected_k))
m2.metric("Final WCSS (Inertia)", f"{final_inertia:.2f}")
m3.metric("Silhouette Score", f"{final_silhouette:.4f}")

st.caption(
    "Note: K-Means is an unsupervised learning algorithm; there are no ground-truth labels "
    "in this dataset to compute classification accuracy. Evaluation relies on Inertia, "
    "Silhouette Score, cluster sizes, and visual separation."
)

# Cluster visualization
if len(selected_features) == 2:
    st.plotly_chart(
        plot_clusters_2d(
            clustered_df,
            selected_features[0],
            selected_features[1],
            centroids_orig,
            selected_features,
        ),
        use_container_width=True,
    )
else:
    vis_col1, vis_col2 = st.columns(2)
    with vis_col1:
        x_axis = st.selectbox("X-Axis Feature", selected_features, index=0)
    with vis_col2:
        y_axis = st.selectbox("Y-Axis Feature", selected_features, index=1)

    if x_axis == y_axis:
        st.warning("Select two different features for the 2D scatter plot.")
    else:
        st.plotly_chart(
            plot_clusters_2d(clustered_df, x_axis, y_axis, centroids_orig, selected_features),
            use_container_width=True,
        )

    if len(selected_features) >= 3:
        st.plotly_chart(
            plot_clusters_3d(clustered_df, selected_features, centroids_orig),
            use_container_width=True,
        )

st.divider()
st.subheader("Step 3: Save Model & Preprocessing Pipeline (Joblib)")
if st.button("💾 Save Trained Model & Scaler to models/kmeans_bundle.joblib"):
    saved_path = save_clustering_bundle(
        model=model,
        scaler=scaler,
        feature_names=selected_features,
        n_clusters=int(selected_k),
        random_state=int(random_state),
        inertia=final_inertia,
        sil_score=final_silhouette,
        path=DEFAULT_MODEL_PATH,
    )
    st.success(f"Model bundle saved successfully to `{saved_path.relative_to(DEFAULT_MODEL_PATH.parents[1])}`!")
