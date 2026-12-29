"""
Data Analyst Agent — Streamlit Application Entry Point (Phase 2).

Provides a clean, modular dashboard interface with sidebar navigation,
CSV/Excel dataset upload, and real Pandas-based dataset inspection.

Note: LLM, RAG, persistent memory, agentic workflows, and PDF report
generation are intentionally NOT implemented in Phase 2.
"""

from __future__ import annotations

import streamlit as st

from src.ui.pages import (
    render_ai_assistant_page,
    render_dashboard_page,
    render_data_analysis_page,
    render_reports_page,
)
from src.ui.styles import apply_custom_styles
from src.utils.data_inspector import inspect_dataset
from src.utils.data_loader import load_dataset

NAV_ITEMS = ["Dashboard", "Data Analysis", "AI Assistant", "Reports"]


def _clear_dataset_state() -> None:
    """Remove any loaded dataset and profile from session state."""
    st.session_state["dataset_df"] = None
    st.session_state["dataset_name"] = None
    st.session_state["dataset_profile"] = None
    st.session_state["dataset_signature"] = None


def _init_session_state() -> None:
    """Initialize required session state keys on first run."""
    for key in (
        "dataset_df",
        "dataset_name",
        "dataset_profile",
        "dataset_signature",
    ):
        if key not in st.session_state:
            st.session_state[key] = None


def _handle_file_upload(uploaded_file) -> str | None:
    """
    Validate and load an uploaded CSV/Excel file into session state.

    Returns an error message string if loading fails, otherwise None.
    """
    if uploaded_file is None:
        _clear_dataset_state()
        return None

    signature = (uploaded_file.name, uploaded_file.size)
    if st.session_state["dataset_signature"] == signature:
        return None

    try:
        df = load_dataset(uploaded_file)
        profile = inspect_dataset(df)
    except ValueError as exc:
        _clear_dataset_state()
        return str(exc)
    except Exception as exc:
        _clear_dataset_state()
        return f"Unexpected error while processing '{uploaded_file.name}': {exc}"

    st.session_state["dataset_df"] = df
    st.session_state["dataset_name"] = uploaded_file.name
    st.session_state["dataset_profile"] = profile
    st.session_state["dataset_signature"] = signature
    return None


def main() -> None:
    """Configure and run the Data Analyst Agent Streamlit app."""
    st.set_page_config(
        page_title="Data Analyst Agent",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_custom_styles()
    _init_session_state()

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <h2>📊 Data Analyst Agent</h2>
                <p>Phase 2 &bull; Basic Streamlit Dashboard</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=0,
        )

        st.divider()
        st.markdown("### Upload Dataset")
        uploaded_file = st.file_uploader(
            "Choose a CSV or Excel file",
            type=["csv", "xlsx"],
            help="Supported formats: .csv and .xlsx",
        )

        upload_error = _handle_file_upload(uploaded_file)
        if upload_error:
            st.error(upload_error)
        elif st.session_state["dataset_name"] is not None:
            st.success(f"Loaded: **{st.session_state['dataset_name']}**")

        st.divider()
        st.caption("Built with Python, Streamlit & Pandas")

    df = st.session_state["dataset_df"]
    dataset_name = st.session_state["dataset_name"]
    profile = st.session_state["dataset_profile"]

    if selected_page == "Dashboard":
        render_dashboard_page(df, dataset_name, profile)
    elif selected_page == "Data Analysis":
        render_data_analysis_page(df, dataset_name, profile)
    elif selected_page == "AI Assistant":
        render_ai_assistant_page(
            df,
            dataset_name,
            st.session_state["dataset_signature"],
        )
    elif selected_page == "Reports":
        render_reports_page(df, dataset_name)


if __name__ == "__main__":
    main()
