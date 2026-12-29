"""
Page rendering functions for the Data Analyst Agent Streamlit interface.

Each sidebar navigation item maps to one focused, beginner-friendly function:
- Dashboard
- Data Analysis
- AI Assistant (placeholder — Phase 2)
- Reports (placeholder — Phase 2)
"""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.ui.styles import render_hero_banner
from src.utils.data_inspector import get_categorical_summary, get_numeric_summary


def render_dashboard_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
    profile: dict[str, Any] | None,
) -> None:
    """Render the Dashboard page with welcome banner and uploaded dataset overview."""
    render_hero_banner()

    if df is None or profile is None:
        st.subheader("Welcome! Get started in 3 steps")
        col1, col2, col3 = st.columns(3)
        with col1:
            with st.container(border=True):
                st.markdown("#### 1. Upload Data")
                st.write(
                    "Use the file uploader in the sidebar to load a **CSV** or "
                    "**Excel (.xlsx)** dataset."
                )
        with col2:
            with st.container(border=True):
                st.markdown("#### 2. Inspect Quality")
                st.write(
                    "Instantly review row and column counts, column names, data types, "
                    "and missing values using **Pandas**."
                )
        with col3:
            with st.container(border=True):
                st.markdown("#### 3. Explore Deeper")
                st.write(
                    "Switch to **Data Analysis** for summary statistics. AI Assistant "
                    "and PDF Reports will be added in future phases."
                )

        st.info(
            "No dataset uploaded yet. Upload a CSV or Excel file from the sidebar "
            "to inspect your data."
        )
        return

    st.subheader(f"Dataset Overview: `{dataset_name}`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows", f"{profile['num_rows']:,}")
    m2.metric("Columns", f"{profile['num_cols']:,}")
    m3.metric("Missing Values", f"{profile['total_missing']:,}")
    m4.metric("Completeness", f"{profile['completeness_pct']:.2f}%")

    st.markdown("### Dataset Preview")
    preview_rows = st.slider(
        "Number of rows to preview",
        min_value=5,
        max_value=min(100, max(5, profile["num_rows"])),
        value=min(10, max(5, profile["num_rows"])),
        step=5,
        key="dashboard_preview_rows",
    )
    st.dataframe(df.head(preview_rows), width="stretch")

    left_col, right_col = st.columns([1, 1.35])

    with left_col:
        with st.container(border=True):
            st.markdown("#### Column Names")
            st.caption(
                f"{len(profile['numeric_columns'])} numeric · "
                f"{len(profile['categorical_columns'])} non-numeric · "
                f"{profile['duplicate_rows']:,} duplicate row(s)"
            )
            chips_html = "".join(
                f'<span class="col-chip">{escape(col)}</span>'
                for col in profile["column_names"]
            )
            st.markdown(chips_html, unsafe_allow_html=True)

    with right_col:
        with st.container(border=True):
            st.markdown("#### Missing Values Summary")
            st.dataframe(
                profile["missing_summary"],
                width="stretch",
                hide_index=True,
            )


def render_data_analysis_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
    profile: dict[str, Any] | None,
) -> None:
    """Render deterministic Pandas inspection and summary statistics."""
    st.title("Data Analysis")
    st.caption("Powered by Pandas — showing real dataset statistics with no fabricated results.")

    if df is None or profile is None:
        st.warning("Please upload a CSV or Excel dataset in the sidebar to run basic analysis.")
        return

    st.success(f"Active dataset: **{dataset_name}** ({profile['num_rows']:,} rows × {profile['num_cols']:,} columns)")

    tab_schema, tab_missing, tab_stats, tab_sample = st.tabs(
        ["Schema & Columns", "Missing Values", "Summary Statistics", "Full Preview"]
    )

    with tab_schema:
        st.markdown("#### Column Data Types & Non-Null Counts")
        st.dataframe(
            profile["missing_summary"][["Column", "Data Type", "Non-Null Count"]],
            width="stretch",
            hide_index=True,
        )

    with tab_missing:
        st.markdown("#### Missing Values Breakdown")
        missing_only = profile["missing_summary"][
            profile["missing_summary"]["Missing Count"] > 0
        ]
        if missing_only.empty:
            st.success("Great news — this dataset has no missing values.")
        else:
            st.dataframe(missing_only, width="stretch", hide_index=True)

        st.markdown("#### All Columns Missing Status")
        st.dataframe(profile["missing_summary"], width="stretch", hide_index=True)

    with tab_stats:
        numeric_summary = get_numeric_summary(df)
        categorical_summary = get_categorical_summary(df)

        st.markdown("#### Numeric Columns (`describe()`)")
        if numeric_summary is not None:
            st.dataframe(numeric_summary, width="stretch")
        else:
            st.info("No numeric columns were detected in this dataset.")

        st.markdown("#### Non-Numeric Columns (`describe()`)")
        if categorical_summary is not None:
            st.dataframe(categorical_summary, width="stretch")
        else:
            st.info("No non-numeric columns were detected in this dataset.")

    with tab_sample:
        st.markdown("#### Dataset Rows")
        max_rows = max(1, profile["num_rows"])
        rows_to_show = st.number_input(
            "Rows to display",
            min_value=1,
            max_value=min(500, max_rows),
            value=min(25, max_rows),
            step=10,
        )
        st.dataframe(df.head(int(rows_to_show)), width="stretch")


def render_ai_assistant_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
) -> None:
    """Render an honest placeholder page for the upcoming Agentic AI module."""
    st.title("AI Assistant")
    st.info(
        "The **AI Assistant** is planned for upcoming phases. In Phase 2, no LLM, RAG, "
        "persistent memory, or agentic workflow logic is enabled yet."
    )

    with st.container(border=True):
        st.markdown("### Planned Capabilities")
        st.markdown(
            """
            - **Natural-language Q&A** powered by a configurable LLM provider.
            - **Multi-step agentic workflow** that plans tasks and calls verified Python tools.
            - **RAG knowledge retrieval** using curated analytics documentation in ChromaDB.
            - **Persistent memory** storing past questions and insights in SQLite.
            """
        )

    if df is not None:
        st.caption(
            f"Ready for future integration: active dataset `{dataset_name}` is currently loaded."
        )
    else:
        st.caption("Upload a dataset in the sidebar to inspect it on the Dashboard or Data Analysis pages.")


def render_reports_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
) -> None:
    """Render an honest placeholder page for the upcoming PDF reporting module."""
    st.title("Reports")
    st.info(
        "Automated **PDF Report Generation** is planned for a later phase. "
        "No reports are generated in Phase 2."
    )

    with st.container(border=True):
        st.markdown("### Planned Report Contents")
        st.markdown(
            """
            - Executive summary and dataset overview table.
            - Key findings from real Pandas/NumPy analysis tools.
            - Embedded static Plotly charts exported with Kaleido.
            - Actionable recommendations compiled with ReportLab.
            """
        )

    if df is not None:
        st.caption(
            f"Currently loaded dataset: `{dataset_name}` — ready for reporting once implemented."
        )
    else:
        st.caption("Upload a dataset in the sidebar to begin exploring your data.")
