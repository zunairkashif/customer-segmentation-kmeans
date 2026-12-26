"""Page 1: Exploratory Data Analysis (EDA) for the Customer Segmentation app."""

import sys
from pathlib import Path
import streamlit as st

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from utils.data_loader import get_dataset_summary, load_default_dataset  # noqa: E402
from utils.visualizations import (  # noqa: E402
    plot_correlation_heatmap,
    plot_gender_distribution,
    plot_income_vs_spending,
    plot_numeric_distribution,
)

st.set_page_config(
    page_title="Data Exploration | Customer Segmentation",
    page_icon="🔍",
    layout="wide",
)

if "raw_df" not in st.session_state:
    st.session_state["raw_df"] = load_default_dataset()
    st.session_state["dataset_source"] = "Default: data/Mall_Customers.csv"

df = st.session_state["raw_df"]
summary = get_dataset_summary(df)

st.title("🔍 1. Data Exploration & Analysis")
st.caption(f"Active dataset: `{st.session_state['dataset_source']}`")

# --- Overview Metrics ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows (Customers)", summary["rows"])
c2.metric("Columns (Features)", summary["columns"])
c3.metric("Missing Values", summary["total_missing"])
c4.metric("Duplicate Records", summary["duplicate_count"])

st.subheader("Dataset Preview")
st.dataframe(df.head(15), use_container_width=True)

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Column Schema & Missing-Value Analysis")
    st.dataframe(summary["dtypes_table"], use_container_width=True, hide_index=True)

with col_right:
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe().T.round(2), use_container_width=True)

st.divider()
st.subheader("Feature Distributions")

# 1. Gender Distribution
if "Gender" in df.columns:
    g_col1, g_col2 = st.columns([2, 1])
    with g_col1:
        st.plotly_chart(plot_gender_distribution(df, "Gender"), use_container_width=True)
    with g_col2:
        gender_counts = df["Gender"].value_counts()
        st.markdown("### What this tells us")
        st.markdown(
            "\n".join(
                [f"- **{k}**: {v} customers ({v / len(df) * 100:.1f}%)" for k, v in gender_counts.items()]
            )
        )
        st.markdown(
            "Gender is kept for **post-clustering segment profiling** rather than distance-based "
            "K-Means clustering, because categorical labels do not have a natural Euclidean distance."
        )

# 2. Age, Annual Income, Spending Score Distributions
dist_cols = [
    ("Age", "Age Distribution of Customers", "#636EFA"),
    ("Annual Income (k$)", "Annual Income (k$) Distribution", "#00CC96"),
    ("Spending Score (1-100)", "Spending Score (1-100) Distribution", "#EF553B"),
]

for col_name, title, color in dist_cols:
    if col_name in df.columns:
        st.plotly_chart(
            plot_numeric_distribution(df, col_name, title, color=color),
            use_container_width=True,
        )

st.divider()
st.subheader("Feature Relationships & Correlation")

rel_col1, rel_col2 = st.columns([3, 2])
with rel_col1:
    if "Annual Income (k$)" in df.columns and "Spending Score (1-100)" in df.columns:
        color_by = "Gender" if "Gender" in df.columns else None
        st.plotly_chart(
            plot_income_vs_spending(df, "Annual Income (k$)", "Spending Score (1-100)", color_by),
            use_container_width=True,
        )
        st.caption(
            "Visualizing Annual Income vs. Spending Score reveals natural groupings "
            "(for example, high-income/high-spending vs. high-income/low-spending customers), "
            "making these two variables strong primary features for K-Means."
        )

with rel_col2:
    corr_cols = [c for c in summary["numeric_columns"] if c.lower() not in {"customerid", "customer_id", "id"}]
    if len(corr_cols) >= 2:
        fig_corr = plot_correlation_heatmap(df, corr_cols)
        st.pyplot(fig_corr)
        st.caption(
            "Correlation values near 0 indicate that Age, Annual Income, and Spending Score "
            "capture distinct aspects of customer behavior rather than redundant information."
        )
