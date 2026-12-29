"""
Unit tests for the Phase 3 Data Analysis Engine (`src/analysis`).

Uses small synthetic DataFrames with known expected values to verify numerical
statistics, categorical frequencies, correlations, missing values, duplicates,
IQR outlier detection, and edge cases.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.categorical import (
    analyze_categorical_column,
    build_categorical_summary_table,
    get_categorical_columns,
)
from src.analysis.correlation import compute_correlation_matrix
from src.analysis.descriptive import compute_descriptive_statistics
from src.analysis.numerical import (
    analyze_all_numerical,
    analyze_numerical_column,
    detect_outliers_iqr,
)
from src.analysis.quality import assess_data_quality


def test_descriptive_statistics_known_values():
    df = pd.DataFrame({"score": [10, 20, 20, 30, 40]})
    result = compute_descriptive_statistics(df)

    assert len(result) == 1
    row = result.iloc[0]
    assert row["Column"] == "score"
    assert row["Count"] == 5
    assert row["Mean"] == pytest.approx(24.0)
    assert row["Median"] == pytest.approx(20.0)
    assert row["Mode"] == "20.0"
    assert row["Std Dev"] == pytest.approx(11.4018, abs=1e-3)
    assert row["Variance"] == pytest.approx(130.0)
    assert row["Min"] == pytest.approx(10.0)
    assert row["Max"] == pytest.approx(40.0)
    assert row["Range"] == pytest.approx(30.0)
    assert row["25th Percentile"] == pytest.approx(20.0)
    assert row["50th Percentile"] == pytest.approx(20.0)
    assert row["75th Percentile"] == pytest.approx(30.0)


def test_missing_values_not_treated_as_zero():
    df = pd.DataFrame({"val": [10.0, np.nan, 20.0, np.nan, 30.0]})
    desc = compute_descriptive_statistics(df)
    row = desc.iloc[0]
    # Mean of [10, 20, 30] is 20.0 (not 12.0 if NaNs were treated as 0)
    assert row["Count"] == 3
    assert row["Mean"] == pytest.approx(20.0)
    assert row["Min"] == pytest.approx(10.0)

    info = analyze_numerical_column(df, "val")
    assert info["missing_count"] == 2
    assert info["missing_pct"] == pytest.approx(40.0)
    assert "40.0%" in info["interpretation"]


def test_numerical_only_dataset():
    df = pd.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40]})
    assert get_categorical_columns(df) == []
    results = analyze_all_numerical(df)
    assert len(results) == 2
    corr = compute_correlation_matrix(df)
    assert corr["matrix"].loc["a", "b"] == pytest.approx(1.0)
    assert len(corr["strong_positive"]) == 1
    assert any("causation" in text.lower() for text in corr["explanations"])


def test_categorical_only_dataset():
    df = pd.DataFrame({"city": ["Lahore", "Karachi", "Lahore", "Islamabad", "Lahore"]})
    desc = compute_descriptive_statistics(df)
    assert desc.empty

    corr = compute_correlation_matrix(df)
    assert corr["matrix"].empty
    assert corr["warning"] is not None

    cat = analyze_categorical_column(df, "city")
    assert cat["unique_count"] == 3
    assert cat["most_frequent"]["category"] == "Lahore"
    assert cat["most_frequent"]["count"] == 3
    assert cat["most_frequent"]["percentage"] == pytest.approx(60.0)
    assert cat["least_frequent"]["count"] == 1

    summary_table = build_categorical_summary_table(df)
    assert len(summary_table) == 3
    assert summary_table["Count"].sum() == 5


def test_categorical_high_cardinality_grouping():
    df = pd.DataFrame({"item": [f"cat_{i}" for i in range(15)] + ["cat_0", "cat_0"]})
    cat = analyze_categorical_column(df, "item", top_n=5)
    assert cat["is_high_cardinality"] is True
    assert cat["unique_count"] == 15
    assert len(cat["display_distribution"]) == 6  # top 5 + Other row
    assert cat["display_distribution"].iloc[-1]["Category"].startswith("Other (")
    assert cat["display_distribution"]["Count"].sum() == 17


def test_correlation_strong_negative_and_constant_column():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4, 5],
            "neg": [10, 8, 6, 4, 2],
            "const": [7, 7, 7, 7, 7],
        }
    )
    corr = compute_correlation_matrix(df)
    matrix = corr["matrix"]

    assert matrix.loc["x", "neg"] == pytest.approx(-1.0)
    assert pd.isna(matrix.loc["x", "const"])
    assert "const" in corr["constant_columns"]
    assert len(corr["strong_negative"]) == 1
    assert corr["warning"] is not None
    assert any("causation" in text.lower() for text in corr["explanations"])


def test_constant_numerical_column_analysis():
    df = pd.DataFrame({"c": [5.0, 5.0, 5.0, 5.0]})
    info = analyze_numerical_column(df, "c")
    assert info["stats"]["std"] == pytest.approx(0.0)
    assert info["stats"]["variance"] == pytest.approx(0.0)
    assert info["stats"]["range"] == pytest.approx(0.0)
    assert info["outliers"]["outlier_count"] == 0
    assert "constant" in info["interpretation"].lower()


def test_outlier_detection_iqr():
    series = pd.Series([10, 11, 12, 12, 13, 14, 15, 100])
    result = detect_outliers_iqr(series)
    assert result["outlier_count"] == 1
    assert 100.0 in result["outlier_values"]
    assert result["upper_bound"] < 100.0


def test_duplicate_detection_and_quality_report_immutability():
    df = pd.DataFrame(
        {
            "id": [1, 1, 2, 3],
            "name": ["Alice", "Alice", None, "Charlie"],
            "score": [10, 10, 20, 30],
        }
    )
    original_copy = df.copy(deep=True)
    quality = assess_data_quality(df)

    assert quality["num_rows"] == 4
    assert quality["num_cols"] == 3
    assert quality["duplicate_rows"] == 1
    assert quality["duplicate_pct"] == pytest.approx(25.0)
    assert quality["total_missing"] == 1
    assert quality["completeness_pct"] == pytest.approx(round((11 / 12) * 100, 2))
    # Ensure original DataFrame was not modified
    pd.testing.assert_frame_equal(df, original_copy)


def test_empty_dataset():
    df = pd.DataFrame()
    assert compute_descriptive_statistics(df).empty
    assert compute_correlation_matrix(df)["matrix"].empty
    assert build_categorical_summary_table(df).empty

    quality = assess_data_quality(df)
    assert quality["num_rows"] == 0
    assert quality["num_cols"] == 0
    assert quality["total_missing"] == 0
    assert quality["duplicate_rows"] == 0
    assert quality["completeness_pct"] == 0.0
    assert quality["quality_report"].empty


def test_fewer_than_two_numerical_columns_correlation():
    df = pd.DataFrame({"only_num": [1, 2, 3], "cat": ["a", "b", "c"]})
    corr = compute_correlation_matrix(df)
    assert corr["matrix"].empty
    assert corr["warning"] is not None


def test_categorical_all_categories_tied():
    df = pd.DataFrame({"color": ["Red", "Blue", "Green", "Red", "Blue", "Green"]})
    cat = analyze_categorical_column(df, "color")

    assert cat["all_tied"] is True
    assert cat["most_frequent"]["category"] == "All categories tied"
    assert cat["least_frequent"]["category"] == "All categories tied"
    assert cat["most_frequent"]["count"] == 2
    assert cat["least_frequent"]["count"] == 2


def test_categorical_tied_highest_and_lowest():
    df = pd.DataFrame({"grade": ["A", "A", "A", "B", "B", "B", "C", "D"]})
    cat = analyze_categorical_column(df, "grade")

    assert cat["all_tied"] is False
    assert cat["most_frequent"]["category"] == "A, B"
    assert cat["most_frequent"]["categories"] == ["A", "B"]
    assert cat["most_frequent"]["count"] == 3
    assert cat["least_frequent"]["category"] == "C, D"
    assert cat["least_frequent"]["categories"] == ["C", "D"]
    assert cat["least_frequent"]["count"] == 1


def test_numerical_multiple_modes():
    df = pd.DataFrame({"bimodal": [10, 10, 20, 20, 30]})
    desc = compute_descriptive_statistics(df)
    assert desc.iloc[0]["Mode"] == "Multiple (10.0, 20.0)"

    info = analyze_numerical_column(df, "bimodal")
    assert info["stats"]["mode"] is None
    assert info["stats"]["modes"] == [10.0, 20.0]
    assert info["stats"]["mode_summary"] == "Multiple (10.0, 20.0)"


def test_numerical_all_unique_and_many_tied_modes():
    df_unique = pd.DataFrame({"u": [1, 2, 3, 4]})
    desc_unique = compute_descriptive_statistics(df_unique)
    assert desc_unique.iloc[0]["Mode"] == "No unique mode (all tied)"

    df_many = pd.DataFrame({"m": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7]})
    desc_many = compute_descriptive_statistics(df_many)
    assert desc_many.iloc[0]["Mode"] == "Multiple modes (6 tied)"
