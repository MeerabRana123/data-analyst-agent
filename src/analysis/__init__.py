"""
Data Analysis Engine package for Data Analyst Agent (Phase 3).

Provides modular, deterministic, testable functions built with Pandas and NumPy
for descriptive statistics, numerical & categorical profiling, correlation
analysis, data quality assessment, and interactive Plotly visualizations.
"""

from src.analysis.categorical import (
    analyze_all_categorical,
    analyze_categorical_column,
    build_categorical_summary_table,
    get_categorical_columns,
)
from src.analysis.correlation import (
    compute_correlation_matrix,
    explain_correlations,
)
from src.analysis.descriptive import compute_descriptive_statistics
from src.analysis.numerical import (
    analyze_all_numerical,
    analyze_numerical_column,
    detect_outliers_iqr,
    get_numerical_columns,
)
from src.analysis.quality import assess_data_quality, get_dtype_summary

__all__ = [
    "compute_descriptive_statistics",
    "get_numerical_columns",
    "detect_outliers_iqr",
    "analyze_numerical_column",
    "analyze_all_numerical",
    "get_categorical_columns",
    "analyze_categorical_column",
    "analyze_all_categorical",
    "build_categorical_summary_table",
    "compute_correlation_matrix",
    "explain_correlations",
    "assess_data_quality",
    "get_dtype_summary",
]
