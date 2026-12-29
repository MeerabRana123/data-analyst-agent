"""
Data quality assessment module.

Evaluates missing values, duplicate rows, dataset completeness, IQR-based
potential outliers, and data types without modifying the original DataFrame.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analysis.numerical import detect_outliers_iqr


def get_dtype_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary table of how many columns belong to each data type."""
    if len(df.columns) == 0:
        return pd.DataFrame(columns=["Data Type", "Column Count"])

    counts = df.dtypes.astype(str).value_counts()
    return pd.DataFrame(
        {
            "Data Type": counts.index.astype(str),
            "Column Count": counts.values.astype(int),
        }
    )


def assess_data_quality(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute comprehensive data quality metrics without altering `df`.

    Returns a dictionary containing dataset-level counts/percentages, a
    column-level `quality_report` DataFrame (suitable for CSV export), and a
    `dtype_summary` DataFrame.
    """
    num_rows, num_cols = df.shape
    total_cells = num_rows * num_cols
    total_missing = int(df.isna().sum().sum()) if total_cells > 0 else 0
    missing_pct = round((total_missing / total_cells) * 100, 2) if total_cells > 0 else 0.0
    completeness_pct = (
        round(((total_cells - total_missing) / total_cells) * 100, 2)
        if total_cells > 0
        else 0.0
    )

    if num_rows > 0 and num_cols > 0:
        duplicate_mask = df.duplicated()
        duplicate_rows = int(duplicate_mask.sum())
        duplicate_pct = round((duplicate_rows / num_rows) * 100, 2)
    else:
        duplicate_rows = 0
        duplicate_pct = 0.0

    report_columns = [
        "Column",
        "Data Type",
        "Non-Null Count",
        "Missing Count",
        "Missing (%)",
        "Unique Values",
        "Potential Outliers (IQR)",
    ]
    rows: list[dict[str, object]] = []
    total_outliers = 0

    for col in df.columns:
        series = df[col]
        non_null_count = int(series.notna().sum())
        col_missing = int(series.isna().sum())
        col_missing_pct = round((col_missing / num_rows) * 100, 2) if num_rows > 0 else 0.0
        unique_vals = int(series.dropna().nunique())

        if pd.api.types.is_numeric_dtype(series):
            outlier_info = detect_outliers_iqr(series)
            outlier_count = int(outlier_info["outlier_count"])
            total_outliers += outlier_count
        else:
            outlier_count = 0

        rows.append(
            {
                "Column": str(col),
                "Data Type": str(series.dtype),
                "Non-Null Count": non_null_count,
                "Missing Count": col_missing,
                "Missing (%)": col_missing_pct,
                "Unique Values": unique_vals,
                "Potential Outliers (IQR)": outlier_count,
            }
        )

    quality_report = pd.DataFrame(rows, columns=report_columns)

    return {
        "num_rows": num_rows,
        "num_cols": num_cols,
        "total_cells": total_cells,
        "total_missing": total_missing,
        "missing_pct": missing_pct,
        "completeness_pct": completeness_pct,
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": duplicate_pct,
        "total_outliers": total_outliers,
        "quality_report": quality_report,
        "dtype_summary": get_dtype_summary(df),
    }
