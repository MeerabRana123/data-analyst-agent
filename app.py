"""
Data Analyst Agent — Streamlit Application Entry Point.

Provides a clean, modular dashboard interface with sidebar navigation,
CSV/Excel dataset upload, Pandas/NumPy/Plotly data analysis, Gemini-powered
AI Assistant with controlled tool calling, persistent SQLite session memory,
and a separate Knowledge Base page for RAG document management.
"""

from __future__ import annotations

import streamlit as st

from src.llm.chat import (
    KEY_SESSION_ID,
    init_chat_state,
    load_session_into_state,
    start_new_conversation,
)
from src.memory import MemoryError, MemoryStore
from src.ui.pages import (
    render_ai_assistant_page,
    render_dashboard_page,
    render_data_analysis_page,
    render_knowledge_base_page,
    render_reports_page,
)
from src.ui.styles import apply_custom_styles
from src.utils.data_inspector import inspect_dataset
from src.utils.data_loader import load_dataset

NAV_ITEMS = ["Dashboard", "Data Analysis", "AI Assistant", "Knowledge Base", "Reports"]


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


    if "memory_store" not in st.session_state:
        try:
            st.session_state["memory_store"] = MemoryStore()
        except MemoryError:
            st.session_state["memory_store"] = None
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Dashboard"
    init_chat_state(st.session_state)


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

    memory_store = st.session_state.get("memory_store")
    if memory_store is not None:
        try:
            memory_store.save_dataset_profile(
                dataset_signature=signature,
                dataset_name=uploaded_file.name,
                profile=profile,
            )
        except MemoryError:
            pass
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
                <p>Agentic AI Data Analysis Dashboard</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current_index = (
            NAV_ITEMS.index(st.session_state["active_page"])
            if st.session_state["active_page"] in NAV_ITEMS
            else 0
        )
        selected_page = st.radio(
            "Navigation",
            options=NAV_ITEMS,
            index=current_index,
        )
        st.session_state["active_page"] = selected_page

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

        memory_store = st.session_state.get("memory_store")
        if memory_store is not None:
            st.divider()
            st.markdown("### Recent Sessions")
            if st.button("New Conversation", width="stretch"):
                start_new_conversation(
                    st.session_state,
                    active_dataset_signature=st.session_state["dataset_signature"],
                )
                st.session_state["active_page"] = "AI Assistant"
                st.rerun()

            try:
                saved_sessions = memory_store.list_sessions(limit=15)
            except MemoryError:
                saved_sessions = []

            if saved_sessions:
                session_labels = {
                    s["session_id"]: f"{s['title']} ({s['session_id'][:6]})"
                    for s in saved_sessions
                }
                session_ids = [s["session_id"] for s in saved_sessions]
                active_sid = st.session_state.get(KEY_SESSION_ID)
                default_idx = session_ids.index(active_sid) if active_sid in session_ids else 0

                chosen_sid = st.selectbox(
                    "Load saved conversation",
                    options=session_ids,
                    index=default_idx,
                    format_func=lambda sid: session_labels[sid],
                    key="sidebar_session_select",
                )
                if st.button("Load Session", width="stretch"):
                    try:
                        load_session_into_state(
                            state=st.session_state,
                            memory_store=memory_store,
                            session_id=chosen_sid,
                            active_dataset_signature=st.session_state["dataset_signature"],
                        )
                        st.session_state["active_page"] = "AI Assistant"
                        st.rerun()
                    except (ValueError, MemoryError) as exc:
                        st.error(f"Could not load session: {exc}")
            else:
                st.caption("No saved conversations yet.")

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
            memory_store=st.session_state.get("memory_store"),
            dataset_profile=profile,
        )
    elif selected_page == "Knowledge Base":
        render_knowledge_base_page()
    elif selected_page == "Reports":
        render_reports_page(df, dataset_name)


if __name__ == "__main__":
    main()
