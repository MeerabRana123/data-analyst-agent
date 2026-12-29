"""
Basic Pandas dataset inspection utilities for Data Analyst Agent.

Computes real, deterministic dataset metadata (shape, column names, types,
missing values summary, duplicates, and basic descriptive statistics) without
any LLM calls or fabricated values.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Build a dictionary of basic inspection metrics for a DataFrame.

    Args:
        df: Loaded Pandas DataFrame.

    Returns:
        Dictionary containing row/column counts, column names, missing values
        summary DataFrame, completeness percentage, and duplicate row count.
    """
    num_rows, num_cols = df.shape
    total_cells = num_rows * num_cols
    missing_counts = df.isna().sum()
    total_missing = int(missing_counts.sum())
    completeness_pct = (
        round(((total_cells - total_missing) / total_cells) * 100, 2)
        if total_cells > 0
        else 0.0
    )
    duplicate_rows = int(df.duplicated().sum()) if num_rows > 0 else 0

    missing_summary_df = pd.DataFrame(
        {
            "Column": df.columns.astype(str),
            "Data Type": [str(dtype) for dtype in df.dtypes],
            "Non-Null Count": [int(df[col].notna().sum()) for col in df.columns],
            "Missing Count": [int(missing_counts[col]) for col in df.columns],
            "Missing (%)": [
                round((int(missing_counts[col]) / num_rows) * 100, 2)
                if num_rows > 0
                else 0.0
                for col in df.columns
            ],
        }
    )

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

    return {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "column_names": [str(col) for col in df.columns],
        "numeric_columns": [str(col) for col in numeric_cols],
        "categorical_columns": [str(col) for col in categorical_cols],
        "total_missing": total_missing,
        "completeness_pct": completeness_pct,
        "duplicate_rows": duplicate_rows,
        "missing_summary": missing_summary_df,
    }


def get_numeric_summary(df: pd.DataFrame) -> pd.DataFrame | None:
    """Return Pandas descriptive statistics for numeric columns, or None if none exist."""
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return None
    return numeric_df.describe().transpose()


def get_categorical_summary(df: pd.DataFrame) -> pd.DataFrame | None:
    """Return Pandas summary for non-numeric columns, or None if none exist."""
    cat_df = df.select_dtypes(exclude="number")
    if cat_df.empty:
        return None
    return cat_df.astype(str).describe().transpose()
