"""
Descriptive statistics module for numerical columns.

Calculates count, mean, median, mode, standard deviation, variance, minimum,
maximum, range, and 25th/50th/75th percentiles using Pandas and NumPy.
Missing values (NaN) are ignored in calculations and never treated as zero.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_modes(series: pd.Series) -> list[float]:
    """
    Return all modes of a non-empty numeric series (ignoring NaN), sorted ascending.

    Returns an empty list when the series has no valid numeric values.
    """
    clean = series.dropna()
    if clean.empty:
        return []
    modes = clean.mode()
    if modes.empty:
        return []
    return sorted(float(v) for v in modes.tolist())


def format_mode_summary(series: pd.Series, max_display: int = 5) -> str:
    """
    Format the mode(s) of a numeric series as a clear, PyArrow-safe string.

    - Single unique mode: returns rounded value (e.g., '20.0').
    - Multiple modes (up to `max_display`): lists all modes clearly.
    - All values unique (no repeated value): returns 'No unique mode (all tied)'.
    - More than `max_display` tied modes: indicates count clearly.
    - No valid values: returns 'N/A'.
    """
    clean = series.dropna()
    modes = compute_modes(clean)
    if not modes:
        return "N/A"
    if len(modes) == 1:
        return str(round(modes[0], 4))
    if len(modes) == len(clean):
        return "No unique mode (all tied)"
    if len(modes) <= max_display:
        formatted = ", ".join(str(round(m, 4)) for m in modes)
        return f"Multiple ({formatted})"
    return f"Multiple modes ({len(modes)} tied)"


def compute_mode(series: pd.Series) -> float | None:
    """
    Return the unique mode of a numeric series (ignoring NaN), or None if there
    are no valid values or multiple tied modes.
    """
    modes = compute_modes(series)
    if len(modes) == 1:
        return modes[0]
    return None


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive statistics for all numerical columns in a DataFrame.

    Args:
        df: Input DataFrame (never modified in place).

    Returns:
        DataFrame with one row per numerical column and columns:
        Column, Count, Mean, Median, Mode, Std Dev, Variance, Min, Max,
        Range, 25th Percentile, 50th Percentile, 75th Percentile.
        Returns an empty DataFrame with the same schema if there are no
        numerical columns.
    """
    columns = [
        "Column",
        "Count",
        "Mean",
        "Median",
        "Mode",
        "Std Dev",
        "Variance",
        "Min",
        "Max",
        "Range",
        "25th Percentile",
        "50th Percentile",
        "75th Percentile",
    ]

    numeric_df = df.select_dtypes(include="number")
    # Exclude boolean columns because Pandas treats bool as non-numeric in most
    # contexts, though checking explicitly avoids surprises.
    if numeric_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        count = int(series.count())

        if count == 0:
            rows.append(
                {
                    "Column": str(col),
                    "Count": 0,
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": "N/A",
                    "Std Dev": np.nan,
                    "Variance": np.nan,
                    "Min": np.nan,
                    "Max": np.nan,
                    "Range": np.nan,
                    "25th Percentile": np.nan,
                    "50th Percentile": np.nan,
                    "75th Percentile": np.nan,
                }
            )
            continue

        values = series.to_numpy(dtype=float)
        mean_val = float(np.mean(values))
        median_val = float(np.median(values))
        mode_summary = format_mode_summary(series)
        # Sample std/variance (ddof=1) when count > 1, matching Pandas defaults.
        std_val = float(np.std(values, ddof=1)) if count > 1 else 0.0
        var_val = float(np.var(values, ddof=1)) if count > 1 else 0.0
        min_val = float(np.min(values))
        max_val = float(np.max(values))
        range_val = max_val - min_val
        p25, p50, p75 = np.percentile(values, [25, 50, 75])

        rows.append(
            {
                "Column": str(col),
                "Count": count,
                "Mean": round(mean_val, 4),
                "Median": round(median_val, 4),
                "Mode": mode_summary,
                "Std Dev": round(std_val, 4),
                "Variance": round(var_val, 4),
                "Min": round(min_val, 4),
                "Max": round(max_val, 4),
                "Range": round(range_val, 4),
                "25th Percentile": round(float(p25), 4),
                "50th Percentile": round(float(p50), 4),
                "75th Percentile": round(float(p75), 4),
            }
        )

    return pd.DataFrame(rows, columns=columns)
