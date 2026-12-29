"""
Correlation analysis module using Pearson correlation.

Safely handles datasets with fewer than two numerical columns, constant
columns, and undefined (NaN) correlations. Explanations explicitly state that
correlation measures linear association and does not prove causation.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analysis.numerical import get_numerical_columns


def _identify_constant_columns(numeric_df: pd.DataFrame) -> list[str]:
    """Return column names whose non-null values have zero variation."""
    constant_cols: list[str] = []
    for col in numeric_df.columns:
        clean = numeric_df[col].dropna()
        if clean.nunique() <= 1:
            constant_cols.append(str(col))
    return constant_cols


def compute_correlation_matrix(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute the Pearson correlation matrix for numerical columns.

    Returns a dictionary containing:
        - `matrix`: DataFrame (empty if fewer than 2 numerical columns)
        - `numerical_columns`: list of numerical column names
        - `constant_columns`: list of columns with <= 1 unique non-null value
        - `strong_positive`: list of dicts for pairs with r >= 0.7
        - `strong_negative`: list of dicts for pairs with r <= -0.7
        - `explanations`: list of human-readable factual statements
        - `warning`: optional message when correlation cannot be fully computed
    """
    num_cols = get_numerical_columns(df)
    if len(num_cols) < 2:
        return {
            "matrix": pd.DataFrame(),
            "numerical_columns": num_cols,
            "constant_columns": _identify_constant_columns(df[num_cols]) if num_cols else [],
            "strong_positive": [],
            "strong_negative": [],
            "explanations": [],
            "warning": (
                "At least two numerical columns are required to compute a "
                "Pearson correlation matrix."
            ),
        }

    numeric_df = df[num_cols]
    constant_cols = _identify_constant_columns(numeric_df)
    matrix = numeric_df.corr(method="pearson").round(4)

    strong_positive: list[dict[str, Any]] = []
    strong_negative: list[dict[str, Any]] = []
    undefined_pairs: int = 0

    col_list = list(matrix.columns)
    for i in range(len(col_list)):
        for j in range(i + 1, len(col_list)):
            c1, c2 = str(col_list[i]), str(col_list[j])
            val = matrix.iloc[i, j]
            if pd.isna(val):
                undefined_pairs += 1
                continue
            r = float(val)
            pair = {"column_1": c1, "column_2": c2, "r": round(r, 4)}
            if r >= 0.7:
                strong_positive.append(pair)
            elif r <= -0.7:
                strong_negative.append(pair)

    strong_positive.sort(key=lambda item: item["r"], reverse=True)
    strong_negative.sort(key=lambda item: item["r"])

    explanations = explain_correlations(
        strong_positive=strong_positive,
        strong_negative=strong_negative,
        constant_columns=constant_cols,
        undefined_pairs=undefined_pairs,
    )

    warning: str | None = None
    if constant_cols:
        cols_str = ", ".join(constant_cols)
        warning = (
            f"Constant or single-value column(s) detected ({cols_str}). "
            "Pearson correlation is undefined (NaN) for columns with zero variance."
        )

    return {
        "matrix": matrix,
        "numerical_columns": num_cols,
        "constant_columns": constant_cols,
        "strong_positive": strong_positive,
        "strong_negative": strong_negative,
        "explanations": explanations,
        "warning": warning,
    }


def explain_correlations(
    strong_positive: list[dict[str, Any]],
    strong_negative: list[dict[str, Any]],
    constant_columns: list[str] | None = None,
    undefined_pairs: int = 0,
    threshold: float = 0.7,
) -> list[str]:
    """Generate clear, factual explanations of strong Pearson correlations."""
    explanations: list[str] = []

    for pair in strong_positive:
        explanations.append(
            f"Strong positive linear association between '{pair['column_1']}' and "
            f"'{pair['column_2']}' (r = {pair['r']:.4f}): as one increases, the other tends to increase."
        )

    for pair in strong_negative:
        explanations.append(
            f"Strong negative linear association between '{pair['column_1']}' and "
            f"'{pair['column_2']}' (r = {pair['r']:.4f}): as one increases, the other tends to decrease."
        )

    if not strong_positive and not strong_negative:
        explanations.append(
            f"No strong linear correlations (|r| >= {threshold}) were found among the defined column pairs."
        )

    if constant_columns:
        explanations.append(
            f"Correlation is undefined for constant column(s): {', '.join(constant_columns)}."
        )
    elif undefined_pairs > 0:
        explanations.append(
            f"{undefined_pairs} column pair(s) produced undefined correlations due to insufficient overlapping non-null data."
        )

    explanations.append(
        "Note: Correlation measures linear association only and does not prove causation."
    )
    return explanations
