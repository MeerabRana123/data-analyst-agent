"""
Interactive Plotly visualization builders for Data Analyst Agent (Phase 3).

Creates clean, labeled Plotly figures for numerical, categorical, and
relationship analyses while handling missing values and high-cardinality
columns gracefully.
"""

from __future__ import annotations

import pandas as pd

try:
    import plotly.express as px
    import plotly.graph_objects as go

    PLOTLY_AVAILABLE = True
except ImportError:  # pragma: no cover - depends on environment
    px = None  # type: ignore[assignment]
    go = None  # type: ignore[assignment]
    PLOTLY_AVAILABLE = False

from src.analysis.categorical import analyze_categorical_column


def is_plotly_available() -> bool:
    """Return True if Plotly is installed and importable."""
    return PLOTLY_AVAILABLE


def _require_plotly() -> None:
    """Raise a clear ImportError when Plotly is not installed."""
    if not PLOTLY_AVAILABLE:
        raise ImportError(
            "Plotly is required to generate interactive charts. "
            "Install it with: pip install plotly"
        )


def create_histogram(df: pd.DataFrame, column: str):
    """Create an interactive histogram for a numerical column."""
    _require_plotly()
    clean = df[[column]].dropna()
    if clean.empty or not pd.api.types.is_numeric_dtype(df[column]):
        return None

    fig = px.histogram(
        clean,
        x=column,
        nbins=min(30, max(5, int(clean[column].nunique()))),
        title=f"Distribution of {column}",
        labels={column: str(column), "count": "Frequency"},
        color_discrete_sequence=["#4F46E5"],
        template="plotly_white",
    )
    fig.update_layout(yaxis_title="Frequency", bargap=0.05)
    return fig


def create_box_plot(df: pd.DataFrame, column: str):
    """Create an interactive box plot to inspect spread and potential outliers."""
    _require_plotly()
    clean = df[[column]].dropna()
    if clean.empty or not pd.api.types.is_numeric_dtype(df[column]):
        return None

    fig = px.box(
        clean,
        y=column,
        points="outliers",
        title=f"Box Plot of {column}",
        labels={column: str(column)},
        color_discrete_sequence=["#6366F1"],
        template="plotly_white",
    )
    return fig


def create_bar_chart(df: pd.DataFrame, column: str, top_n: int = 10):
    """
    Create a bar chart showing category frequencies for a categorical column.

    Groups minor categories beyond `top_n` into 'Other (...)' to keep the
    chart readable on high-cardinality columns.
    """
    _require_plotly()
    analysis = analyze_categorical_column(df, column, top_n=top_n)
    dist = analysis["display_distribution"]
    if dist.empty:
        return None

    title_suffix = (
        f" (Top {top_n} + Other)" if analysis["is_high_cardinality"] else ""
    )
    fig = px.bar(
        dist,
        x="Category",
        y="Count",
        text="Count",
        title=f"Category Frequency: {column}{title_suffix}",
        labels={"Category": str(column), "Count": "Count"},
        color_discrete_sequence=["#4F46E5"],
        template="plotly_white",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(xaxis_tickangle=-25)
    return fig


def create_pie_chart(df: pd.DataFrame, column: str, max_categories: int = 8):
    """
    Create a pie chart for a low-cardinality categorical column.

    Returns None when the column is empty or has more than `max_categories`
    unique values, since pie charts become cluttered with too many slices.
    """
    _require_plotly()
    analysis = analyze_categorical_column(df, column, top_n=max_categories)
    if analysis["unique_count"] == 0 or analysis["unique_count"] > max_categories:
        return None

    dist = analysis["distribution"]
    fig = px.pie(
        dist,
        names="Category",
        values="Count",
        title=f"Proportion of {column}",
        hole=0.35,
        template="plotly_white",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def create_scatter_plot(df: pd.DataFrame, x_col: str, y_col: str):
    """Create an interactive scatter plot for two selected numerical columns."""
    _require_plotly()
    if (
        x_col not in df.columns
        or y_col not in df.columns
        or not pd.api.types.is_numeric_dtype(df[x_col])
        or not pd.api.types.is_numeric_dtype(df[y_col])
    ):
        return None

    clean = df[[x_col, y_col]].dropna()
    if clean.empty:
        return None

    fig = px.scatter(
        clean,
        x=x_col,
        y=y_col,
        title=f"{x_col} vs. {y_col}",
        labels={x_col: str(x_col), y_col: str(y_col)},
        color_discrete_sequence=["#4F46E5"],
        opacity=0.8,
        template="plotly_white",
    )
    return fig


def create_correlation_heatmap(corr_matrix: pd.DataFrame):
    """Create an interactive Pearson correlation heatmap."""
    _require_plotly()
    if corr_matrix.empty or corr_matrix.shape[0] < 2:
        return None

    labels = [str(c) for c in corr_matrix.columns]
    z_values = corr_matrix.to_numpy()
    text_values = [
        ["" if pd.isna(v) else f"{v:.2f}" for v in row]
        for row in z_values
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_values,
            x=labels,
            y=labels,
            text=text_values,
            texttemplate="%{text}",
            colorscale="RdBu",
            zmin=-1,
            zmax=1,
            colorbar={"title": "Pearson r"},
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title="Pearson Correlation Heatmap",
        template="plotly_white",
        xaxis_title="Column",
        yaxis_title="Column",
        height=max(420, 60 * len(labels)),
    )
    return fig
