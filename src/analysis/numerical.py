"""
Numerical column analysis module.

Provides per-column statistics, IQR-based potential outlier detection,
missing-value percentages, and short factual interpretations. Missing values
are ignored in numeric calculations and never replaced with zero.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analysis.descriptive import compute_mode, compute_modes, format_mode_summary


def get_numerical_columns(df: pd.DataFrame) -> list[str]:
    """Return a list of numerical column names in the DataFrame."""
    return [str(col) for col in df.select_dtypes(include="number").columns]


def detect_outliers_iqr(series: pd.Series) -> dict[str, Any]:
    """
    Detect potential outliers in a numerical Series using the IQR method.

    Bounds are defined as:
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

    Returns a dictionary containing q1, q3, iqr, lower_bound, upper_bound,
    outlier_count, outlier_pct (of non-null values), and outlier_values (list).
    """
    clean = series.dropna().astype(float)
    n = len(clean)
    if n < 4:
        return {
            "q1": None,
            "q3": None,
            "iqr": None,
            "lower_bound": None,
            "upper_bound": None,
            "outlier_count": 0,
            "outlier_pct": 0.0,
            "outlier_values": [],
        }

    q1, q3 = np.percentile(clean.to_numpy(), [25, 75])
    iqr = float(q3 - q1)
    lower = float(q1 - 1.5 * iqr)
    upper = float(q3 + 1.5 * iqr)

    mask = (clean < lower) | (clean > upper)
    outlier_vals = clean[mask].tolist()
    outlier_count = int(mask.sum())
    outlier_pct = round((outlier_count / n) * 100, 2) if n > 0 else 0.0

    return {
        "q1": round(float(q1), 4),
        "q3": round(float(q3), 4),
        "iqr": round(iqr, 4),
        "lower_bound": round(lower, 4),
        "upper_bound": round(upper, 4),
        "outlier_count": outlier_count,
        "outlier_pct": outlier_pct,
        "outlier_values": [round(float(v), 4) for v in outlier_vals[:20]],
    }


def _build_interpretation(
    col_name: str,
    stats: dict[str, Any],
    missing_pct: float,
    outliers: dict[str, Any],
) -> str:
    """Create a concise, factual interpretation string for a numerical column."""
    if stats["count"] == 0:
        return f"'{col_name}' contains only missing values; no numeric statistics could be computed."

    parts: list[str] = []

    if stats["std"] == 0:
        parts.append(
            f"All non-null values in '{col_name}' are constant ({stats['min']})."
        )
    else:
        parts.append(
            f"Values in '{col_name}' range from {stats['min']} to {stats['max']} "
            f"(mean: {stats['mean']}, median: {stats['median']}, std: {stats['std']})."
        )
        if stats["mean"] is not None and stats["median"] is not None:
            diff = stats["mean"] - stats["median"]
            threshold = 0.25 * stats["std"] if stats["std"] else 0
            if threshold > 0 and abs(diff) > threshold:
                direction = "right (higher values)" if diff > 0 else "left (lower values)"
                parts.append(
                    f"The mean differs noticeably from the median, indicating the distribution may be skewed to the {direction}."
                )

    if missing_pct > 0:
        parts.append(f"{missing_pct}% of rows are missing values (excluded from calculations).")
    else:
        parts.append("There are no missing values.")

    if outliers["outlier_count"] > 0:
        parts.append(
            f"The IQR method flagged {outliers['outlier_count']} potential outlier(s) "
            f"({outliers['outlier_pct']}% of non-null values) outside [{outliers['lower_bound']}, {outliers['upper_bound']}]."
        )
    elif stats["count"] >= 4:
        parts.append("No potential outliers were detected by the IQR method.")

    return " ".join(parts)


def analyze_numerical_column(df: pd.DataFrame, column: str) -> dict[str, Any]:
    """
    Perform detailed numerical analysis on a single column.

    Raises:
        KeyError: If the column does not exist.
        ValueError: If the column is not numerical.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' does not exist in the DataFrame.")
    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"Column '{column}' is not numerical (dtype: {df[column].dtype}).")

    raw_series = df[column]
    total_rows = len(df)
    missing_count = int(raw_series.isna().sum())
    missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0

    clean = raw_series.dropna().astype(float)
    count = int(clean.count())

    if count == 0:
        stats: dict[str, Any] = {
            "count": 0,
            "mean": None,
            "median": None,
            "mode": None,
            "modes": [],
            "mode_summary": "N/A",
            "std": None,
            "variance": None,
            "min": None,
            "max": None,
            "range": None,
            "p25": None,
            "p50": None,
            "p75": None,
        }
    else:
        vals = clean.to_numpy()
        unique_mode = compute_mode(clean)
        all_modes = [round(m, 4) for m in compute_modes(clean)]
        mode_summary = format_mode_summary(clean)
        min_val = float(np.min(vals))
        max_val = float(np.max(vals))
        p25, p50, p75 = np.percentile(vals, [25, 50, 75])
        stats = {
            "count": count,
            "mean": round(float(np.mean(vals)), 4),
            "median": round(float(np.median(vals)), 4),
            "mode": round(unique_mode, 4) if unique_mode is not None else None,
            "modes": all_modes,
            "mode_summary": mode_summary,
            "std": round(float(np.std(vals, ddof=1)), 4) if count > 1 else 0.0,
            "variance": round(float(np.var(vals, ddof=1)), 4) if count > 1 else 0.0,
            "min": round(min_val, 4),
            "max": round(max_val, 4),
            "range": round(max_val - min_val, 4),
            "p25": round(float(p25), 4),
            "p50": round(float(p50), 4),
            "p75": round(float(p75), 4),
        }

    outliers = detect_outliers_iqr(raw_series)
    interpretation = _build_interpretation(str(column), stats, missing_pct, outliers)

    return {
        "column": str(column),
        "dtype": str(raw_series.dtype),
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "stats": stats,
        "outliers": outliers,
        "interpretation": interpretation,
    }


def analyze_all_numerical(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Run numerical analysis for every numerical column in the DataFrame."""
    return [analyze_numerical_column(df, col) for col in get_numerical_columns(df)]
