"""
Approved Phase 3 data-analysis tool wrappers for Gemini tool calling (Phase 5).

Every function delegates directly to the existing Phase 3 modules in
`src.analysis` without duplicating calculations or modifying user data.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.analysis.categorical import (
    analyze_categorical_column,
    get_categorical_columns,
)
from src.analysis.correlation import compute_correlation_matrix
from src.analysis.descriptive import compute_descriptive_statistics
from src.analysis.numerical import (
    analyze_numerical_column,
    detect_outliers_iqr,
    get_numerical_columns,
)
from src.analysis.quality import assess_data_quality
from src.tools.registry import ToolRegistry, ToolSpec, to_json_safe


def _validate_column(df: pd.DataFrame, column: Any, require_numeric: bool = False) -> str:
    """Validate that `column` is a non-empty string present in `df.columns`."""
    if not isinstance(column, str) or not column.strip():
        raise ValueError("Argument 'column' must be a non-empty string.")
    col_name = column.strip()
    if col_name not in df.columns:
        available = ", ".join(str(c) for c in df.columns[:25])
        raise ValueError(
            f"Column '{col_name}' does not exist in the uploaded dataset. "
            f"Available columns: {available}."
        )
    if require_numeric and not pd.api.types.is_numeric_dtype(df[col_name]):
        numeric_cols = ", ".join(get_numerical_columns(df)) or "none"
        raise ValueError(
            f"Column '{col_name}' is not numerical (dtype: {df[col_name].dtype}). "
            f"Available numerical columns: {numeric_cols}."
        )
    return col_name


def _tool_get_descriptive_statistics(df: pd.DataFrame) -> dict[str, Any]:
    desc_df = compute_descriptive_statistics(df)
    if desc_df.empty:
        return {"rows": [], "message": "No numerical columns found in the dataset."}
    return {"statistics": to_json_safe(desc_df)}


def _tool_analyze_numerical_column(df: pd.DataFrame, column: Any) -> dict[str, Any]:
    col = _validate_column(df, column, require_numeric=True)
    return to_json_safe(analyze_numerical_column(df, col))


def _tool_analyze_categorical_column(
    df: pd.DataFrame,
    column: Any,
    top_n: Any = 10,
) -> dict[str, Any]:
    col = _validate_column(df, column, require_numeric=False)
    if isinstance(top_n, bool) or not isinstance(top_n, int):
        raise ValueError("Argument 'top_n' must be an integer between 1 and 50.")
    if top_n < 1 or top_n > 50:
        raise ValueError("Argument 'top_n' must be between 1 and 50.")

    result = analyze_categorical_column(df, col, top_n=top_n)
    return {
        "column": result["column"],
        "dtype": result["dtype"],
        "unique_count": result["unique_count"],
        "missing_count": result["missing_count"],
        "missing_pct": result["missing_pct"],
        "all_tied": result["all_tied"],
        "most_frequent": to_json_safe(result["most_frequent"]),
        "least_frequent": to_json_safe(result["least_frequent"]),
        "is_high_cardinality": result["is_high_cardinality"],
        "display_distribution": to_json_safe(result["display_distribution"]),
        "available_categorical_columns": get_categorical_columns(df),
    }


def _tool_get_correlation_analysis(df: pd.DataFrame) -> dict[str, Any]:
    corr = compute_correlation_matrix(df)
    matrix_dict = (
        to_json_safe(corr["matrix"].to_dict()) if not corr["matrix"].empty else {}
    )
    return {
        "numerical_columns": corr["numerical_columns"],
        "constant_columns": corr["constant_columns"],
        "strong_positive": to_json_safe(corr["strong_positive"]),
        "strong_negative": to_json_safe(corr["strong_negative"]),
        "explanations": corr["explanations"],
        "warning": corr["warning"],
        "matrix": matrix_dict,
    }


def _tool_get_missing_values_analysis(df: pd.DataFrame) -> dict[str, Any]:
    quality = assess_data_quality(df)
    report = quality["quality_report"]
    missing_cols = report[["Column", "Data Type", "Missing Count", "Missing (%)"]].sort_values(
        by="Missing Count",
        ascending=False,
    )
    return {
        "num_rows": quality["num_rows"],
        "num_cols": quality["num_cols"],
        "total_missing": quality["total_missing"],
        "missing_pct": quality["missing_pct"],
        "completeness_pct": quality["completeness_pct"],
        "columns": to_json_safe(missing_cols),
    }


def _tool_get_duplicate_analysis(df: pd.DataFrame) -> dict[str, Any]:
    quality = assess_data_quality(df)
    return {
        "num_rows": quality["num_rows"],
        "duplicate_rows": quality["duplicate_rows"],
        "duplicate_pct": quality["duplicate_pct"],
        "note": "Original dataset is never modified or deduplicated automatically.",
    }


def _tool_detect_outliers(df: pd.DataFrame, column: Any) -> dict[str, Any]:
    col = _validate_column(df, column, require_numeric=True)
    result = detect_outliers_iqr(df[col])
    return {
        "column": col,
        "method": "IQR (1.5 * IQR rule)",
        **to_json_safe(result),
    }


def _tool_find_rows_by_value(
    df: pd.DataFrame,
    column: Any,
    operation: Any,
) -> dict[str, Any]:
    col = _validate_column(df, column, require_numeric=True)
    if not isinstance(operation, str) or not operation.strip():
        raise ValueError("Argument 'operation' must be either 'max' or 'min'.")
    op = operation.strip().lower()
    if op not in {"max", "min"}:
        raise ValueError("Argument 'operation' must be either 'max' or 'min'.")

    non_null = df[col].dropna()
    if non_null.empty:
        return {
            "column": col,
            "operation": op,
            "value": None,
            "match_count": 0,
            "rows": [],
            "message": f"Column '{col}' contains only missing values; no {op} row could be found.",
        }

    target_value = non_null.max() if op == "max" else non_null.min()
    mask = (df[col] == target_value).fillna(False)
    matching_df = df.loc[mask]

    return {
        "column": col,
        "operation": op,
        "value": to_json_safe(target_value),
        "match_count": int(len(matching_df)),
        "rows": to_json_safe(matching_df),
    }


def register_knowledge_tool(registry: ToolRegistry, rag_service: Any) -> ToolRegistry:
    """
    Register the controlled `retrieve_knowledge` tool backed by `RAGService`.

    Retrieval errors are returned as structured tool errors inside
    `ToolRegistry.execute()` so unrelated analysis workflows never crash.
    """

    def _tool_retrieve_knowledge(
        df: pd.DataFrame,  # noqa: ARG001 - kept for uniform ToolRegistry signature
        query: Any,
        top_k: Any = 3,
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Argument 'query' must be a non-empty string.")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1 or top_k > 10:
            raise ValueError("Argument 'top_k' must be an integer between 1 and 10.")

        results = rag_service.retrieve(query=query.strip(), top_k=top_k)
        return {
            "note": (
                "These snippets are reference material from the curated knowledge base, "
                "NOT actual statistics from the uploaded dataset."
            ),
            "result_count": len(results),
            "results": [hit.to_dict() for hit in results],
        }

    registry.register(
        ToolSpec(
            name="retrieve_knowledge",
            description=(
                "Search the curated analytics knowledge base (RAG) for reference "
                "documentation, statistical definitions, or methodology guidelines. "
                "Returns snippets with source filenames — cite them in your answer "
                "and clearly label them as reference material (NOT uploaded dataset statistics)."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "query": {
                        "type": "STRING",
                        "description": "Natural-language search query for reference knowledge.",
                    },
                    "top_k": {
                        "type": "INTEGER",
                        "description": "Number of reference snippets to return (1 to 10). Defaults to 3.",
                    },
                },
                "required": ["query"],
            },
            func=_tool_retrieve_knowledge,
            allowed_args=frozenset({"query", "top_k"}),
            required_args=frozenset({"query"}),
        )
    )
    return registry


def get_default_tool_registry(rag_service: Any | None = None) -> ToolRegistry:
    """
    Create and return the registry containing all approved tools.

    Pass a `RAGService` instance to additionally register the controlled
    `retrieve_knowledge` tool without affecting existing callers/tests.
    """
    registry = ToolRegistry()

    registry.register(
        ToolSpec(
            name="get_descriptive_statistics",
            description=(
                "Compute descriptive statistics (count, mean, median, mode, std dev, "
                "variance, min, max, range, 25th/50th/75th percentiles) for all "
                "numerical columns in the uploaded dataset."
            ),
            parameters={"type": "OBJECT", "properties": {}},
            func=_tool_get_descriptive_statistics,
        )
    )

    registry.register(
        ToolSpec(
            name="analyze_numerical_column",
            description=(
                "Perform detailed analysis on a single numerical column including "
                "data type, statistics, missing value percentage, IQR outlier count, "
                "and factual interpretation."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "column": {
                        "type": "STRING",
                        "description": "Exact name of the numerical column to analyze.",
                    }
                },
                "required": ["column"],
            },
            func=_tool_analyze_numerical_column,
            allowed_args=frozenset({"column"}),
            required_args=frozenset({"column"}),
        )
    )

    registry.register(
        ToolSpec(
            name="analyze_categorical_column",
            description=(
                "Analyze a categorical (non-numeric) column: unique values, missing "
                "percentage, most and least frequent categories (handling ties), and "
                "top category frequency distribution."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "column": {
                        "type": "STRING",
                        "description": "Exact name of the categorical column to analyze.",
                    },
                    "top_n": {
                        "type": "INTEGER",
                        "description": "Maximum number of top categories to display (1 to 50). Defaults to 10.",
                    },
                },
                "required": ["column"],
            },
            func=_tool_analyze_categorical_column,
            allowed_args=frozenset({"column", "top_n"}),
            required_args=frozenset({"column"}),
        )
    )

    registry.register(
        ToolSpec(
            name="get_correlation_analysis",
            description=(
                "Compute the Pearson correlation matrix across numerical columns, "
                "identifying strong positive/negative linear associations and "
                "constant/undefined columns."
            ),
            parameters={"type": "OBJECT", "properties": {}},
            func=_tool_get_correlation_analysis,
        )
    )

    registry.register(
        ToolSpec(
            name="get_missing_values_analysis",
            description=(
                "Analyze missing values across the entire dataset and per column, "
                "including overall completeness percentage."
            ),
            parameters={"type": "OBJECT", "properties": {}},
            func=_tool_get_missing_values_analysis,
        )
    )

    registry.register(
        ToolSpec(
            name="get_duplicate_analysis",
            description=(
                "Detect duplicate rows in the dataset and return duplicate count "
                "and percentage without modifying the data."
            ),
            parameters={"type": "OBJECT", "properties": {}},
            func=_tool_get_duplicate_analysis,
        )
    )

    registry.register(
        ToolSpec(
            name="detect_outliers",
            description=(
                "Detect potential outliers in a specific numerical column using "
                "the IQR method (Q1 - 1.5*IQR to Q3 + 1.5*IQR)."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "column": {
                        "type": "STRING",
                        "description": "Exact name of the numerical column to check for outliers.",
                    }
                },
                "required": ["column"],
            },
            func=_tool_detect_outliers,
            allowed_args=frozenset({"column"}),
            required_args=frozenset({"column"}),
        )
    )

    registry.register(
        ToolSpec(
            name="find_rows_by_value",
            description=(
                "Find the complete original dataset row(s) containing the maximum "
                "or minimum value of a numerical column. Use this when asked which "
                "product, category, person, or record has the highest or lowest "
                "numerical value. Returns all tied matching rows and ignores missing values."
            ),
            parameters={
                "type": "OBJECT",
                "properties": {
                    "column": {
                        "type": "STRING",
                        "description": "Exact name of the numerical column to evaluate.",
                    },
                    "operation": {
                        "type": "STRING",
                        "description": "Operation to perform: 'max' for highest value or 'min' for lowest value.",
                        "enum": ["max", "min"],
                    },
                },
                "required": ["column", "operation"],
            },
            func=_tool_find_rows_by_value,
            allowed_args=frozenset({"column", "operation"}),
            required_args=frozenset({"column", "operation"}),
        )
    )

    if rag_service is not None:
        register_knowledge_tool(registry, rag_service)

    return registry
