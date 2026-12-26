"""Page 4: Cluster Profiles, Business Insights, and Clustered Dataset Download."""

import sys
from pathlib import Path
from typing import Dict, List
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.clustering import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    get_centroids_in_original_scale,
    load_clustering_bundle,
    predict_with_bundle,
    train_kmeans,
)
from utils.data_loader import get_candidate_clustering_features, load_default_dataset  # noqa: E402
from utils.preprocessing import clean_dataset, scale_features  # noqa: E402
from utils.visualizations import plot_cluster_profiles, plot_cluster_sizes  # noqa: E402

st.set_page_config(
    page_title="Cluster Insights | Customer Segmentation",
    page_icon="💡",
    layout="wide",
)


def describe_segment(row: pd.Series, overall_means: pd.Series) -> Dict[str, str]:
    """Generate a data-driven segment label and business strategy from actual cluster means."""
    inc_col = "Annual Income (k$)"
    spd_col = "Spending Score (1-100)"

    if inc_col in row.index and spd_col in row.index:
        inc_val = row[inc_col]
        spd_val = row[spd_col]
        inc_avg = overall_means[inc_col]
        spd_avg = overall_means[spd_col]

        inc_level = "High" if inc_val >= inc_avg * 1.15 else ("Low" if inc_val <= inc_avg * 0.85 else "Moderate")
        spd_level = "High" if spd_val >= spd_avg * 1.15 else ("Low" if spd_val <= spd_avg * 0.85 else "Moderate")

        if inc_level == "High" and spd_level == "High":
            return {
                "label": "High Income, High Spending (VIP / Target Segment)",
                "strategy": "Prioritize with exclusive loyalty perks, early access to new collections, and personalized VIP concierge offers.",
            }
        if inc_level == "High" and spd_level == "Low":
            return {
                "label": "High Income, Low Spending (Careful / Untapped Potential)",
                "strategy": "Focus on value-driven campaigns, quality assurance, and targeted incentives to convert purchasing capacity into higher spend.",
            }
        if inc_level == "Low" and spd_level == "High":
            return {
                "label": "Low Income, High Spending (Enthusiastic / Impulse Buyers)",
                "strategy": "Engage with flash sales, bundle discounts, and affordable seasonal promotions while encouraging sustainable loyalty.",
            }
        if inc_level == "Low" and spd_level == "Low":
            return {
                "label": "Low Income, Low Spending (Budget-Conscious)",
                "strategy": "Use cost-effective digital channels, clearance alerts, and essential-value coupons rather than high-cost campaigns.",
            }
        return {
            "label": f"{inc_level} Income, {spd_level} Spending (Core / Balanced)",
            "strategy": "Maintain engagement with steady seasonal promotions, cross-selling, and membership point rewards.",
        }

    return {
        "label": f"Segment {row['Cluster']}",
        "strategy": "Tailor marketing messages to the specific feature averages observed in this cluster.",
    }


# Auto-initialize if user lands directly on Page 4
if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = load_default_dataset()
    st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"

if "clustered_df" not in st.session_state:
    df_raw = st.session_state["raw_df"]
    candidates = get_candidate_clustering_features(df_raw)
    defaults = [f for f in ["Annual Income (k$)", "Spending Score (1-100)"] if f in candidates]
    if len(defaults) < 2:
        defaults = candidates[:2]
    cleaned_df, _ = clean_dataset(df_raw, defaults)
    scaled_array, scaler, _ = scale_features(cleaned_df, defaults)
    model, labels, inertia, sil_score = train_kmeans(scaled_array, n_clusters=5, random_state=42)
    clustered_df = cleaned_df.copy()
    clustered_df["Cluster"] = labels
    st.session_state["cleaned_df"] = cleaned_df
    st.session_state["selected_features"] = defaults
    st.session_state["scaled_data"] = scaled_array
    st.session_state["scaler"] = scaler
    st.session_state["kmeans_model"] = model
    st.session_state["clustered_df"] = clustered_df
    st.session_state["centroids_orig"] = get_centroids_in_original_scale(model, scaler)
    st.session_state["selected_k"] = 5
    st.session_state["final_inertia"] = inertia
    st.session_state["final_silhouette"] = sil_score

clustered_df = st.session_state["clustered_df"]
selected_features: List[str] = st.session_state["selected_features"]

st.title("💡 4. Cluster Insights & Business Interpretation")
st.caption(
    f"Showing results for **K = {st.session_state.get('selected_k', clustered_df['Cluster'].nunique())}** "
    f"using features: {', '.join(selected_features)}"
)

# Build real cluster profile summary
numeric_profile_cols = [
    c
    for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"] + selected_features
    if c in clustered_df.columns
]
# Deduplicate preserving order
numeric_profile_cols = list(dict.fromkeys(numeric_profile_cols))

profile_df = (
    clustered_df.groupby("Cluster")[numeric_profile_cols]
    .mean()
    .round(2)
    .reset_index()
)
counts = clustered_df["Cluster"].value_counts().sort_index()
profile_df.insert(1, "Customers", [int(counts[c]) for c in profile_df["Cluster"]])
profile_df.insert(
    2,
    "Share (%)",
    [round(counts[c] / len(clustered_df) * 100, 1) for c in profile_df["Cluster"]],
)

if "Gender" in clustered_df.columns:
    gender_ct = pd.crosstab(clustered_df["Cluster"], clustered_df["Gender"])
    for g_col in gender_ct.columns:
        profile_df[f"{g_col} Count"] = [int(gender_ct.loc[c, g_col]) for c in profile_df["Cluster"]]

profile_df["Cluster"] = profile_df["Cluster"].astype(str)

st.subheader("Cluster Profile Summary Table")
st.dataframe(profile_df, use_container_width=True, hide_index=True)

col1, col2 = st.columns(2)
with col1:
    st.plotly_chart(plot_cluster_sizes(profile_df), use_container_width=True)
with col2:
    st.plotly_chart(plot_cluster_profiles(profile_df, numeric_profile_cols), use_container_width=True)

st.divider()
st.subheader("Segment Interpretations & Marketing Strategies")
overall_means = clustered_df[numeric_profile_cols].mean()

for _, row in profile_df.iterrows():
    insight = describe_segment(row, overall_means)
    with st.container(border=True):
        st.markdown(f"### Cluster {row['Cluster']} — {insight['label']}")
        metric_cols = st.columns(min(4, 1 + len(numeric_profile_cols)))
        metric_cols[0].metric("Customers", f"{row['Customers']} ({row['Share (%)']}%)")
        for idx, col_name in enumerate(numeric_profile_cols[:3], start=1):
            metric_cols[idx].metric(f"Avg {col_name}", f"{row[col_name]:.2f}")
        st.markdown(f"**Recommended Action:** {insight['strategy']}")

st.divider()
st.subheader("🔮 Predict Segment for a New Customer (Saved Model Check)")
if DEFAULT_MODEL_PATH.exists():
    bundle = load_clustering_bundle(DEFAULT_MODEL_PATH)
    st.caption(
        f"Loaded saved Joblib bundle (`K={bundle['n_clusters']}`, features: {', '.join(bundle['feature_names'])})"
    )
    input_cols = st.columns(len(bundle["feature_names"]))
    user_inputs = {}
    for i, feat in enumerate(bundle["feature_names"]):
        col_min = float(clustered_df[feat].min())
        col_max = float(clustered_df[feat].max())
        col_mean = float(clustered_df[feat].mean())
        user_inputs[feat] = input_cols[i].number_input(
            feat, min_value=0.0, max_value=col_max * 2, value=round(col_mean, 1)
        )
    if st.button("Predict Customer Segment"):
        new_row = pd.DataFrame([user_inputs])
        pred_cluster = int(predict_with_bundle(bundle, new_row)[0])
        st.success(f"This customer is assigned to **Cluster {pred_cluster}**.")
else:
    st.info(
        "No saved model bundle found yet. Visit **3. Clustering Analysis** and click "
        "**Save Trained Model & Scaler** to enable single-customer prediction from disk."
    )

st.divider()
st.subheader("⬇️ Download Clustered Dataset")
csv_bytes = clustered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Clustered Customers CSV",
    data=csv_bytes,
    file_name="Mall_Customers_Clustered.csv",
    mime="text/csv",
)
