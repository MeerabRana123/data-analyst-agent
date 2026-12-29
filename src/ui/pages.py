"""
Page rendering functions for the Data Analyst Agent Streamlit interface.

Each sidebar navigation item maps to one focused, beginner-friendly function:
- Dashboard
- Data Analysis (Phase 3 Data Analysis Engine)
- AI Assistant (placeholder — not yet implemented)
- Reports (placeholder — not yet implemented)
"""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.analysis.categorical import (
    analyze_categorical_column,
    build_categorical_summary_table,
    get_categorical_columns,
)
from src.analysis.correlation import compute_correlation_matrix
from src.analysis.descriptive import compute_descriptive_statistics
from src.analysis.numerical import analyze_all_numerical, get_numerical_columns
from src.analysis.quality import assess_data_quality
from src.analysis.visualization import (
    create_bar_chart,
    create_box_plot,
    create_correlation_heatmap,
    create_histogram,
    create_pie_chart,
    create_scatter_plot,
    is_plotly_available,
)
from src.llm.chat import (
    KEY_HISTORY,
    KEY_SESSION_DATASET_NAME,
    KEY_SESSION_READ_ONLY,
    clear_chat_history,
    get_recent_history,
    init_chat_state,
    send_user_message,
    sync_dataset_context,
)
from src.llm.client import (
    GeminiClient,
    LLMConfigurationError,
    LLMError,
    get_llm_config,
)
from src.tools import get_default_tool_registry
from src.ui.styles import render_hero_banner


def _df_to_csv_bytes(df: pd.DataFrame, include_index: bool = False) -> bytes:
    """Encode a DataFrame as UTF-8 CSV bytes for Streamlit downloads."""
    return df.to_csv(index=include_index).encode("utf-8")


def _show_plotly_missing_notice() -> None:
    """Display a helpful notice when Plotly is not installed."""
    st.warning(
        "Interactive charts require **Plotly**, which is not installed in the current "
        "environment. Install it with `pip install plotly` to enable visualizations."
    )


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
                st.markdown("#### 3. Analyze & Visualize")
                st.write(
                    "Open **Data Analysis** for descriptive statistics, correlations, "
                    "outlier detection, interactive charts, and CSV downloads."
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
    """Render the Phase 3 Data Analysis Engine inside organized Streamlit tabs."""
    st.title("Data Analysis")
    st.caption(
        "Deterministic analysis powered by Pandas, NumPy, and Plotly — "
        "no LLM calls and no modified source data."
    )

    if df is None or profile is None:
        st.warning(
            "Please upload a CSV or Excel dataset in the sidebar to run data analysis."
        )
        return

    st.success(
        f"Active dataset: **{dataset_name}** "
        f"({profile['num_rows']:,} rows × {profile['num_cols']:,} columns)"
    )

    plotly_ready = is_plotly_available()
    num_cols = get_numerical_columns(df)
    cat_cols = get_categorical_columns(df)

    tab_num, tab_cat, tab_corr, tab_quality = st.tabs(
        [
            "Descriptive & Numerical",
            "Categorical Analysis",
            "Correlations & Scatter",
            "Data Quality",
        ]
    )

    # ── Tab 1: Descriptive Statistics & Numerical Analysis ────────────────
    with tab_num:
        if not num_cols:
            st.info("This dataset contains no numerical columns to analyze.")
        else:
            desc_df = compute_descriptive_statistics(df)
            st.markdown("### Descriptive Statistics")
            st.dataframe(desc_df, width="stretch", hide_index=True)
            st.download_button(
                label="Download Descriptive Statistics (CSV)",
                data=_df_to_csv_bytes(desc_df),
                file_name="descriptive_statistics.csv",
                mime="text/csv",
                key="dl_descriptive",
            )

            st.markdown("### Numerical Column Insights")
            for info in analyze_all_numerical(df):
                with st.expander(
                    f"{info['column']} ({info['dtype']}) — "
                    f"{info['outliers']['outlier_count']} potential outlier(s), "
                    f"{info['missing_pct']}% missing"
                ):
                    st.write(info["interpretation"])
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Mean", str(info["stats"]["mean"]) if info["stats"]["mean"] is not None else "N/A")
                    c2.metric("Median", str(info["stats"]["median"]) if info["stats"]["median"] is not None else "N/A")
                    c3.metric("Missing (%)", f"{info['missing_pct']}%")
                    c4.metric("Outliers (IQR)", str(info["outliers"]["outlier_count"]))

            st.markdown("### Numerical Visualizations")
            if not plotly_ready:
                _show_plotly_missing_notice()
            else:
                selected_num = st.selectbox(
                    "Select a numerical column to visualize",
                    options=num_cols,
                    key="viz_num_col",
                )
                col_hist, col_box = st.columns(2)
                with col_hist:
                    hist_fig = create_histogram(df, selected_num)
                    if hist_fig is not None:
                        st.plotly_chart(hist_fig, width="stretch")
                    else:
                        st.info(f"Not enough valid numeric values to plot a histogram for '{selected_num}'.")
                with col_box:
                    box_fig = create_box_plot(df, selected_num)
                    if box_fig is not None:
                        st.plotly_chart(box_fig, width="stretch")
                    else:
                        st.info(f"Not enough valid numeric values to plot a box plot for '{selected_num}'.")

    # ── Tab 2: Categorical Data Analysis ──────────────────────────────────
    with tab_cat:
        if not cat_cols:
            st.info("This dataset contains no categorical (non-numeric) columns.")
        else:
            selected_cat = st.selectbox(
                "Select a categorical column",
                options=cat_cols,
                key="analysis_cat_col",
            )
            cat_info = analyze_categorical_column(df, selected_cat, top_n=10)

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Unique Values", f"{cat_info['unique_count']:,}")
            m2.metric("Missing (%)", f"{cat_info['missing_pct']}%")
            m3.metric(
                "Most Frequent",
                cat_info["most_frequent"]["category"]
                if cat_info["most_frequent"]
                else "N/A",
            )
            m4.metric(
                "Least Frequent",
                cat_info["least_frequent"]["category"]
                if cat_info["least_frequent"]
                else "N/A",
            )

            if cat_info["is_high_cardinality"]:
                st.caption(
                    f"Showing top 10 categories plus an aggregated 'Other' row "
                    f"because '{selected_cat}' has {cat_info['unique_count']} unique values."
                )

            st.markdown("#### Frequency Distribution")
            if cat_info["display_distribution"].empty:
                st.info(f"Column '{selected_cat}' contains only missing values.")
            else:
                st.dataframe(
                    cat_info["display_distribution"],
                    width="stretch",
                    hide_index=True,
                )

            st.markdown("#### Categorical Visualizations")
            if not plotly_ready:
                _show_plotly_missing_notice()
            else:
                bar_fig = create_bar_chart(df, selected_cat, top_n=10)
                pie_fig = create_pie_chart(df, selected_cat, max_categories=8)

                if bar_fig is not None and pie_fig is not None:
                    left_v, right_v = st.columns(2)
                    with left_v:
                        st.plotly_chart(bar_fig, width="stretch")
                    with right_v:
                        st.plotly_chart(pie_fig, width="stretch")
                elif bar_fig is not None:
                    st.plotly_chart(bar_fig, width="stretch")
                    st.caption(
                        "Pie chart skipped because this column has more than 8 unique categories."
                    )
                else:
                    st.info("No non-null categories available to visualize.")

            cat_summary_df = build_categorical_summary_table(df)
            st.download_button(
                label="Download Categorical Summary (CSV)",
                data=_df_to_csv_bytes(cat_summary_df),
                file_name="categorical_summary.csv",
                mime="text/csv",
                key="dl_categorical",
            )

    # ── Tab 3: Correlation Analysis & Scatter Plot ────────────────────────
    with tab_corr:
        corr_result = compute_correlation_matrix(df)
        matrix = corr_result["matrix"]

        if corr_result["warning"]:
            st.warning(corr_result["warning"])

        if matrix.empty:
            st.info(
                "Correlation analysis and scatter plots require at least two numerical columns."
            )
        else:
            st.markdown("### Pearson Correlation Matrix")
            st.dataframe(matrix, width="stretch")
            st.download_button(
                label="Download Correlation Matrix (CSV)",
                data=_df_to_csv_bytes(matrix, include_index=True),
                file_name="correlation_matrix.csv",
                mime="text/csv",
                key="dl_correlation",
            )

            st.markdown("### Key Correlation Observations")
            for explanation in corr_result["explanations"]:
                st.write(f"- {explanation}")

            st.markdown("### Correlation Heatmap")
            if not plotly_ready:
                _show_plotly_missing_notice()
            else:
                heatmap_fig = create_correlation_heatmap(matrix)
                if heatmap_fig is not None:
                    st.plotly_chart(heatmap_fig, width="stretch")

            st.markdown("### Scatter Plot (Two Numerical Columns)")
            if not plotly_ready:
                _show_plotly_missing_notice()
            else:
                sc1, sc2 = st.columns(2)
                with sc1:
                    x_col = st.selectbox("X-axis column", options=num_cols, index=0, key="scatter_x")
                with sc2:
                    y_default = 1 if len(num_cols) > 1 else 0
                    y_col = st.selectbox("Y-axis column", options=num_cols, index=y_default, key="scatter_y")

                scatter_fig = create_scatter_plot(df, x_col, y_col)
                if scatter_fig is not None:
                    st.plotly_chart(scatter_fig, width="stretch")
                else:
                    st.info("No overlapping valid numerical values available for this scatter plot.")

    # ── Tab 4: Data Quality Assessment ────────────────────────────────────
    with tab_quality:
        quality = assess_data_quality(df)

        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Completeness", f"{quality['completeness_pct']:.2f}%")
        q2.metric("Missing Cells", f"{quality['total_missing']:,} ({quality['missing_pct']}%)")
        q3.metric("Duplicate Rows", f"{quality['duplicate_rows']:,} ({quality['duplicate_pct']}%)")
        q4.metric("Potential Outliers (IQR)", f"{quality['total_outliers']:,}")

        st.markdown("### Column-Level Quality Report")
        st.dataframe(quality["quality_report"], width="stretch", hide_index=True)
        st.download_button(
            label="Download Data Quality Report (CSV)",
            data=_df_to_csv_bytes(quality["quality_report"]),
            file_name="data_quality_report.csv",
            mime="text/csv",
            key="dl_quality",
        )

        st.markdown("### Data Type Summary")
        st.dataframe(quality["dtype_summary"], width="stretch", hide_index=True)
        st.caption("Original uploaded data is never modified or deleted automatically.")


def render_ai_assistant_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
    dataset_signature: Any = None,
    memory_store: Any | None = None,
    dataset_profile: dict[str, Any] | None = None,
) -> None:
    """Render the Gemini-powered AI Assistant chat interface."""
    st.title("AI Assistant")
    st.caption(
        "Conversational Q&A powered by Google Gemini using bounded summaries and "
        "approved Phase 3 analysis tools, with local SQLite persistence."
    )

    init_chat_state(st.session_state)
    dataset_reset = sync_dataset_context(st.session_state, dataset_signature)
    if dataset_reset:
        st.info("Dataset changed — previous conversation history was cleared to avoid stale context.")

    is_read_only = bool(st.session_state.get(KEY_SESSION_READ_ONLY))
    session_ds_name = st.session_state.get(KEY_SESSION_DATASET_NAME)

    # Read-only past conversation view: display saved messages without calling Gemini
    if is_read_only:
        st.info(
            f"Viewing **read-only** saved session for dataset **`{session_ds_name}`**. "
            f"Upload **`{session_ds_name}`** to continue this conversation, or click "
            "**New Conversation** in the sidebar."
        )
        saved_history = list(st.session_state.get(KEY_HISTORY, []))
        if not saved_history:
            st.caption("This saved session has no messages.")
        for message in saved_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    with st.expander(f"Analysis tools used ({len(tool_calls)})"):
                        for tc in tool_calls:
                            status = tc.get("status", "ok")
                            args_text = f"({tc.get('args', {})})" if tc.get("args") else "()"
                            if status == "ok":
                                st.write(f"- `{tc['name']}{args_text}` — ok")
                            else:
                                st.write(f"- `{tc['name']}{args_text}` — error: {tc.get('error')}")
        return

    config = get_llm_config()
    if not config.is_configured:
        st.warning(
            "**Gemini API key not configured.**\n\n"
            "To enable the AI Assistant:\n"
            "1. Copy `.env.example` to `.env` in the project root.\n"
            "2. Set `GEMINI_API_KEY` to your own Google Gemini API key (never commit `.env`).\n"
            "3. Optionally set `GEMINI_MODEL` (currently defaulting to "
            f"`{config.model}`).\n"
            "4. Restart the Streamlit app."
        )
        return

    if df is None or not dataset_name:
        st.info(
            "Please upload a CSV or Excel dataset in the sidebar before chatting "
            "with the AI Assistant."
        )
        return

    header_col, btn_col = st.columns([3.2, 1])
    with header_col:
        st.success(
            f"Active dataset: **{dataset_name}** · Model: `{config.model}`"
        )
    with btn_col:
        if st.button("Clear Conversation", width="stretch"):
            clear_chat_history(st.session_state, memory_store=memory_store)
            st.rerun()

    st.caption(
        "Tool-enabled mode: Gemini can invoke approved read-only analysis tools "
        "(descriptive stats, numerical/categorical analysis, correlations, missing values, "
        "duplicates, and IQR outliers) on your active dataset."
    )

    history = get_recent_history(st.session_state)
    if not history:
        st.markdown(
            "> Ask a question about your dataset — for example: "
            "*\"Which columns have missing values?\"*, "
            "*\"Check for outliers in my numerical columns.\"*, or "
            "*\"Analyze the correlations and explain what they mean.\"*"
        )

    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                with st.expander(f"Analysis tools used ({len(tool_calls)})"):
                    for tc in tool_calls:
                        status = tc.get("status", "ok")
                        args_text = f"({tc.get('args', {})})" if tc.get("args") else "()"
                        if status == "ok":
                            st.write(f"- `{tc['name']}{args_text}` — ok")
                        else:
                            st.write(f"- `{tc['name']}{args_text}` — error: {tc.get('error')}")

    prompt = st.chat_input("Ask a question about your uploaded dataset...")
    if prompt is not None:
        if not prompt.strip():
            st.warning("Please enter a non-empty question.")
            return

        with st.chat_message("user"):
            st.markdown(prompt.strip())

        with st.chat_message("assistant"):
            with st.spinner("Analyzing with Gemini and approved tools..."):
                try:
                    client = GeminiClient(config=config)
                    tool_registry = get_default_tool_registry()
                    reply = send_user_message(
                        state=st.session_state,
                        user_text=prompt,
                        df=df,
                        dataset_name=dataset_name,
                        dataset_signature=dataset_signature,
                        client=client,
                        tool_registry=tool_registry,
                        memory_store=memory_store,
                        dataset_profile=dataset_profile,
                    )
                    st.markdown(reply)
                    latest_history = get_recent_history(st.session_state, limit=1)
                    latest_tools = (
                        latest_history[0].get("tool_calls") or []
                        if latest_history
                        else []
                    )
                    if latest_tools:
                        with st.expander(f"Analysis tools used ({len(latest_tools)})"):
                            for tc in latest_tools:
                                status = tc.get("status", "ok")
                                args_text = (
                                    f"({tc.get('args', {})})" if tc.get("args") else "()"
                                )
                                if status == "ok":
                                    st.write(f"- `{tc['name']}{args_text}` — ok")
                                else:
                                    st.write(
                                        f"- `{tc['name']}{args_text}` — error: {tc.get('error')}"
                                    )
                except LLMConfigurationError as exc:
                    st.error(str(exc))
                except LLMError as exc:
                    st.error(str(exc))
                except ValueError as exc:
                    st.warning(str(exc))
                except Exception:
                    st.error(
                        "An unexpected error occurred while generating the response. "
                        "Please check your configuration and try again."
                    )


def render_reports_page(
    df: pd.DataFrame | None,
    dataset_name: str | None,
) -> None:
    """Render an honest placeholder page for the upcoming PDF reporting module."""
    st.title("Reports")
    st.info(
        "Automated **PDF Report Generation** is planned for a later phase. "
        "CSV downloads for analysis tables are already available on the **Data Analysis** page."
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
