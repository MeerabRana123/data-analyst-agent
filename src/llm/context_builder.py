"""
Bounded dataset context builder for the Gemini LLM assistant.

Reuses the existing Phase 3 analysis modules (`src.analysis`) to produce a
concise, structured summary of the uploaded dataset without duplicating
calculations or sending an entire raw dataset to the model.
"""

from __future__ import annotations

import pandas as pd

from src.analysis.categorical import analyze_categorical_column, get_categorical_columns
from src.analysis.correlation import compute_correlation_matrix
from src.analysis.descriptive import compute_descriptive_statistics
from src.analysis.numerical import analyze_all_numerical
from src.analysis.quality import assess_data_quality

DEFAULT_MAX_CHARS = 8000
DEFAULT_MAX_NUMERIC_COLS = 12
DEFAULT_MAX_CATEGORICAL_COLS = 10
DEFAULT_TOP_CATEGORIES = 10


def build_dataset_context(
    df: pd.DataFrame,
    dataset_name: str,
    max_numeric_cols: int = DEFAULT_MAX_NUMERIC_COLS,
    max_categorical_cols: int = DEFAULT_MAX_CATEGORICAL_COLS,
    top_categories: int = DEFAULT_TOP_CATEGORIES,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> str:
    """
    Build a concise, factual summary string for the LLM from Phase 3 outputs.

    Args:
        df: Active uploaded DataFrame (never modified).
        dataset_name: Display name of the uploaded file.
        max_numeric_cols: Maximum numerical columns to detail in full.
        max_categorical_cols: Maximum categorical columns to summarize.
        top_categories: Number of top categories shown per categorical column.
        max_chars: Hard upper bound on the returned context length.

    Returns:
        Formatted multi-section summary text suitable for the system prompt.
    """
    quality = assess_data_quality(df)
    sections: list[str] = []

    # 1. Overview & Quality
    sections.append(
        "Dataset Overview:\n"
        f"- File name: {dataset_name}\n"
        f"- Rows: {quality['num_rows']:,}\n"
        f"- Columns: {quality['num_cols']:,}\n"
        f"- Completeness: {quality['completeness_pct']:.2f}%\n"
        f"- Total missing cells: {quality['total_missing']:,} ({quality['missing_pct']}%)\n"
        f"- Duplicate rows: {quality['duplicate_rows']:,} ({quality['duplicate_pct']}%)\n"
        f"- Total potential IQR outliers: {quality['total_outliers']:,}"
    )

    # 2. Schema (column names, data types, missing values)
    if not quality["quality_report"].empty:
        schema_lines = ["Columns & Missing Values:"]
        for _, row in quality["quality_report"].iterrows():
            schema_lines.append(
                f"- {row['Column']} (dtype: {row['Data Type']}, "
                f"missing: {int(row['Missing Count'])} / {row['Missing (%)']}%, "
                f"unique: {int(row['Unique Values'])}, "
                f"IQR outliers: {int(row['Potential Outliers (IQR)'])})"
            )
        sections.append("\n".join(schema_lines))

    # 3. Numerical Descriptive Statistics
    desc_df = compute_descriptive_statistics(df)
    if not desc_df.empty:
        num_lines = ["Numerical Descriptive Statistics:"]
        shown_desc = desc_df.head(max_numeric_cols)
        for _, row in shown_desc.iterrows():
            num_lines.append(
                f"- {row['Column']}: count={int(row['Count'])}, mean={row['Mean']}, "
                f"median={row['Median']}, mode={row['Mode']}, std={row['Std Dev']}, "
                f"var={row['Variance']}, min={row['Min']}, max={row['Max']}, "
                f"range={row['Range']}, Q1={row['25th Percentile']}, "
                f"Q2={row['50th Percentile']}, Q3={row['75th Percentile']}"
            )
        if len(desc_df) > max_numeric_cols:
            num_lines.append(
                f"- ... ({len(desc_df) - max_numeric_cols} additional numerical column(s) omitted to keep context bounded)"
            )
        sections.append("\n".join(num_lines))

        # Short factual notes (includes outlier & missing context)
        notes_lines = ["Numerical Notes:"]
        for info in analyze_all_numerical(df)[:max_numeric_cols]:
            notes_lines.append(f"- {info['column']}: {info['interpretation']}")
        sections.append("\n".join(notes_lines))
    else:
        sections.append("Numerical Descriptive Statistics: None (no numerical columns).")

    # 4. Categorical Summaries
    cat_cols = get_categorical_columns(df)
    if cat_cols:
        cat_lines = ["Categorical Summaries:"]
        for col in cat_cols[:max_categorical_cols]:
            info = analyze_categorical_column(df, col, top_n=top_categories)
            most = info["most_frequent"]["category"] if info["most_frequent"] else "N/A"
            least = info["least_frequent"]["category"] if info["least_frequent"] else "N/A"
            dist_items = [
                f"{r['Category']} ({int(r['Count'])}, {r['Percentage (%)']}%)"
                for _, r in info["display_distribution"].iterrows()
            ]
            dist_text = "; ".join(dist_items) if dist_items else "No non-null values"
            cat_lines.append(
                f"- {col}: unique={info['unique_count']}, missing={info['missing_pct']}%, "
                f"most_frequent={most}, least_frequent={least}. Distribution: {dist_text}"
            )
        if len(cat_cols) > max_categorical_cols:
            cat_lines.append(
                f"- ... ({len(cat_cols) - max_categorical_cols} additional categorical column(s) omitted)"
            )
        sections.append("\n".join(cat_lines))
    else:
        sections.append("Categorical Summaries: None (no categorical columns).")

    # 5. Correlation Summary
    corr = compute_correlation_matrix(df)
    if not corr["matrix"].empty:
        corr_lines = ["Correlation Summary (Pearson):"]
        for explanation in corr["explanations"]:
            corr_lines.append(f"- {explanation}")
        if corr["warning"]:
            corr_lines.append(f"- Warning: {corr['warning']}")
        sections.append("\n".join(corr_lines))
    elif corr["warning"]:
        sections.append(f"Correlation Summary (Pearson): {corr['warning']}")

    context = "\n\n".join(sections)
    if len(context) > max_chars:
        truncation_note = "\n\n[Context truncated to remain within safe prompt size limits.]"
        context = context[: max_chars - len(truncation_note)].rstrip() + truncation_note

    return context
