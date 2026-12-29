"""
Categorical column analysis module.

Calculates unique value counts, category frequencies, percentages, most and
least frequent categories, and handles high-cardinality columns cleanly by
grouping minor categories when generating display distributions.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    """Return non-numeric column names suitable for categorical inspection."""
    return [str(col) for col in df.select_dtypes(exclude="number").columns]


def analyze_categorical_column(
    df: pd.DataFrame,
    column: str,
    top_n: int = 10,
) -> dict[str, Any]:
    """
    Analyze a single categorical (non-numeric) column.

    Args:
        df: Input DataFrame (never modified in place).
        column: Column name to inspect.
        top_n: Maximum number of individual categories to keep in the
            `display_distribution` table before grouping remaining values
            into 'Other (...)'.

    Returns:
        Dictionary containing dtype, unique_count, missing_count, missing_pct,
        most_frequent, least_frequent, is_high_cardinality, full
        `distribution` DataFrame, and capped `display_distribution` DataFrame.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' does not exist in the DataFrame.")

    series = df[column]
    total_rows = len(df)
    missing_count = int(series.isna().sum())
    missing_pct = round((missing_count / total_rows) * 100, 2) if total_rows > 0 else 0.0

    non_null = series.dropna().astype(str)
    non_null_count = len(non_null)
    dist_columns = ["Category", "Count", "Percentage (%)"]

    if non_null_count == 0:
        empty_dist = pd.DataFrame(columns=dist_columns)
        return {
            "column": str(column),
            "dtype": str(series.dtype),
            "unique_count": 0,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "all_tied": False,
            "most_frequent": None,
            "least_frequent": None,
            "is_high_cardinality": False,
            "distribution": empty_dist,
            "display_distribution": empty_dist,
        }

    value_counts = non_null.value_counts(dropna=True)
    unique_count = int(len(value_counts))

    distribution = pd.DataFrame(
        {
            "Category": value_counts.index.astype(str),
            "Count": value_counts.values.astype(int),
            "Percentage (%)": [
                round((int(c) / non_null_count) * 100, 2) for c in value_counts.values
            ],
        },
        columns=dist_columns,
    )

    max_count = int(distribution["Count"].max())
    min_count = int(distribution["Count"].min())
    all_tied = unique_count > 1 and max_count == min_count

    if all_tied:
        tied_pct = float(distribution.iloc[0]["Percentage (%)"])
        all_cats = sorted(distribution["Category"].astype(str).tolist())
        most_frequent = {
            "category": "All categories tied",
            "categories": all_cats,
            "count": max_count,
            "percentage": tied_pct,
        }
        least_frequent = {
            "category": "All categories tied",
            "categories": all_cats,
            "count": min_count,
            "percentage": tied_pct,
        }
    else:
        most_rows = distribution[distribution["Count"] == max_count]
        least_rows = distribution[distribution["Count"] == min_count]
        most_cats = sorted(most_rows["Category"].astype(str).tolist())
        least_cats = sorted(least_rows["Category"].astype(str).tolist())
        most_frequent = {
            "category": ", ".join(most_cats),
            "categories": most_cats,
            "count": max_count,
            "percentage": float(most_rows.iloc[0]["Percentage (%)"]),
        }
        least_frequent = {
            "category": ", ".join(least_cats),
            "categories": least_cats,
            "count": min_count,
            "percentage": float(least_rows.iloc[0]["Percentage (%)"]),
        }

    # Only collapse trailing categories into 'Other' when at least 2 remain;
    # grouping a single category saves no rows and needlessly hides its name.
    is_high_cardinality = unique_count > top_n + 1
    if is_high_cardinality:
        top_part = distribution.head(top_n).copy()
        remaining = distribution.iloc[top_n:]
        other_count = int(remaining["Count"].sum())
        other_pct = round((other_count / non_null_count) * 100, 2)
        other_row = pd.DataFrame(
            [
                {
                    "Category": f"Other ({len(remaining)} categories)",
                    "Count": other_count,
                    "Percentage (%)": other_pct,
                }
            ]
        )
        display_distribution = pd.concat([top_part, other_row], ignore_index=True)
    else:
        display_distribution = distribution.copy()

    return {
        "column": str(column),
        "dtype": str(series.dtype),
        "unique_count": unique_count,
        "missing_count": missing_count,
        "missing_pct": missing_pct,
        "all_tied": all_tied,
        "most_frequent": most_frequent,
        "least_frequent": least_frequent,
        "is_high_cardinality": is_high_cardinality,
        "distribution": distribution,
        "display_distribution": display_distribution,
    }


def analyze_all_categorical(
    df: pd.DataFrame,
    top_n: int = 10,
) -> list[dict[str, Any]]:
    """Run categorical analysis for every non-numeric column in the DataFrame."""
    return [
        analyze_categorical_column(df, col, top_n=top_n)
        for col in get_categorical_columns(df)
    ]


def build_categorical_summary_table(
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """
    Build a flattened CSV-exportable frequency summary across all categorical columns.
    """
    columns = ["Column", "Category", "Count", "Percentage (%)"]
    rows: list[dict[str, object]] = []

    for col in get_categorical_columns(df):
        result = analyze_categorical_column(df, col, top_n=top_n)
        for _, row in result["distribution"].iterrows():
            rows.append(
                {
                    "Column": col,
                    "Category": row["Category"],
                    "Count": int(row["Count"]),
                    "Percentage (%)": float(row["Percentage (%)"]),
                }
            )

    return pd.DataFrame(rows, columns=columns)
