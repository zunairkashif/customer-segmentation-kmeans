"""Visualization helpers using Plotly, Matplotlib, and Seaborn."""

from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns


def plot_gender_distribution(df: pd.DataFrame, gender_col: str = "Gender") -> go.Figure:
    """Create an interactive bar/pie summary of customer gender distribution."""
    counts = df[gender_col].value_counts().reset_index()
    counts.columns = [gender_col, "Count"]
    counts["Percentage"] = (counts["Count"] / counts["Count"].sum() * 100).round(1)

    fig = px.bar(
        counts,
        x=gender_col,
        y="Count",
        color=gender_col,
        text=counts.apply(lambda r: f"{r['Count']} ({r['Percentage']}%)", axis=1),
        title="Customer Distribution by Gender",
        color_discrete_sequence=["#636EFA", "#EF553B", "#00CC96"],
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Gender",
        yaxis_title="Number of Customers",
        showlegend=False,
        yaxis_range=[0, counts["Count"].max() * 1.18],
    )
    return fig


def plot_numeric_distribution(
    df: pd.DataFrame, column: str, title: str, color: str = "#636EFA"
) -> go.Figure:
    """Plot an interactive histogram with a marginal box plot."""
    fig = px.histogram(
        df,
        x=column,
        nbins=20,
        marginal="box",
        title=title,
        color_discrete_sequence=[color],
    )
    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Number of Customers",
        bargap=0.08,
    )
    return fig


def plot_income_vs_spending(
    df: pd.DataFrame,
    x_col: str = "Annual Income (k$)",
    y_col: str = "Spending Score (1-100)",
    color_col: Optional[str] = "Gender",
) -> go.Figure:
    """Create an interactive scatter plot of Annual Income vs. Spending Score."""
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col if color_col and color_col in df.columns else None,
        hover_data=df.columns.tolist(),
        title=f"{x_col} vs. {y_col}",
        opacity=0.85,
    )
    fig.update_traces(marker=dict(size=9, line=dict(width=0.6, color="white")))
    fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, numeric_cols: List[str]) -> plt.Figure:
    """Create a Seaborn correlation heatmap for numeric features."""
    corr = df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Matrix of Numeric Features", pad=12, fontsize=12)
    plt.tight_layout()
    return fig


def plot_elbow_curve(k_values: List[int], inertias: List[float], selected_k: int) -> go.Figure:
    """Plot the Elbow Method (WCSS / Inertia vs. K)."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=k_values,
            y=inertias,
            mode="lines+markers",
            name="WCSS (Inertia)",
            line=dict(color="#636EFA", width=3),
            marker=dict(size=8),
        )
    )
    if selected_k in k_values:
        idx = k_values.index(selected_k)
        fig.add_trace(
            go.Scatter(
                x=[selected_k],
                y=[inertias[idx]],
                mode="markers",
                name=f"Selected K={selected_k}",
                marker=dict(color="#EF553B", size=14, symbol="star"),
            )
        )
    fig.update_layout(
        title="Elbow Method: WCSS (Inertia) vs. Number of Clusters (K)",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Within-Cluster Sum of Squares (Inertia)",
        xaxis=dict(dtick=1),
    )
    return fig


def plot_silhouette_scores(
    k_values: List[int], scores: List[float], selected_k: int
) -> go.Figure:
    """Plot Silhouette Scores across candidate K values."""
    colors = ["#EF553B" if k == selected_k else "#00CC96" for k in k_values]
    fig = go.Figure(
        data=[
            go.Bar(
                x=k_values,
                y=scores,
                marker_color=colors,
                text=[f"{s:.3f}" for s in scores],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title="Silhouette Score Comparison Across K Values",
        xaxis_title="Number of Clusters (K)",
        yaxis_title="Silhouette Score",
        xaxis=dict(dtick=1),
        yaxis_range=[0, max(scores) * 1.18 if scores else 1.0],
    )
    return fig


def plot_clusters_2d(
    df_clustered: pd.DataFrame,
    x_col: str,
    y_col: str,
    centroids_original: np.ndarray,
    feature_names: List[str],
) -> go.Figure:
    """Plot 2D interactive customer clusters with centroids."""
    plot_df = df_clustered.copy()
    plot_df["Cluster"] = plot_df["Cluster"].astype(str)

    fig = px.scatter(
        plot_df,
        x=x_col,
        y=y_col,
        color="Cluster",
        hover_data=plot_df.columns.tolist(),
        title=f"Customer Segments ({x_col} vs. {y_col})",
        category_orders={"Cluster": sorted(plot_df["Cluster"].unique(), key=int)},
    )
    fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=0.6, color="white")))

    x_idx = feature_names.index(x_col)
    y_idx = feature_names.index(y_col)
    fig.add_trace(
        go.Scatter(
            x=centroids_original[:, x_idx],
            y=centroids_original[:, y_idx],
            mode="markers+text",
            name="Centroids",
            text=[f"C{i}" for i in range(len(centroids_original))],
            textposition="top center",
            marker=dict(
                color="black",
                size=16,
                symbol="x",
                line=dict(width=2, color="white"),
            ),
        )
    )
    fig.update_layout(xaxis_title=x_col, yaxis_title=y_col)
    return fig


def plot_clusters_3d(
    df_clustered: pd.DataFrame,
    feature_names: List[str],
    centroids_original: np.ndarray,
) -> go.Figure:
    """Plot 3D interactive customer clusters with centroids when 3+ features are selected."""
    x_col, y_col, z_col = feature_names[0], feature_names[1], feature_names[2]
    plot_df = df_clustered.copy()
    plot_df["Cluster"] = plot_df["Cluster"].astype(str)

    fig = px.scatter_3d(
        plot_df,
        x=x_col,
        y=y_col,
        z=z_col,
        color="Cluster",
        hover_data=plot_df.columns.tolist(),
        title=f"3D Customer Segments ({x_col}, {y_col}, {z_col})",
        category_orders={"Cluster": sorted(plot_df["Cluster"].unique(), key=int)},
    )
    fig.update_traces(marker=dict(size=5, opacity=0.85))
    fig.add_trace(
        go.Scatter3d(
            x=centroids_original[:, 0],
            y=centroids_original[:, 1],
            z=centroids_original[:, 2],
            mode="markers",
            name="Centroids",
            marker=dict(color="black", size=8, symbol="x"),
        )
    )
    return fig


def plot_cluster_sizes(profile_df: pd.DataFrame) -> go.Figure:
    """Plot the number of customers in each cluster."""
    fig = px.bar(
        profile_df,
        x="Cluster",
        y="Customers",
        color="Cluster",
        text="Customers",
        title="Cluster Size Comparison",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Cluster",
        yaxis_title="Number of Customers",
        showlegend=False,
        yaxis_range=[0, profile_df["Customers"].max() * 1.18],
    )
    return fig


def plot_cluster_profiles(profile_df: pd.DataFrame, numeric_cols: List[str]) -> go.Figure:
    """Compare average feature values across clusters using a grouped bar chart."""
    melted = profile_df.melt(
        id_vars=["Cluster"],
        value_vars=numeric_cols,
        var_name="Feature",
        value_name="Average Value",
    )
    fig = px.bar(
        melted,
        x="Cluster",
        y="Average Value",
        color="Feature",
        barmode="group",
        title="Cluster Profile Comparison (Mean Feature Values)",
    )
    fig.update_layout(xaxis_title="Cluster", yaxis_title="Average Value")
    return fig
