"""
Custom CSS styling for the Data Analyst Agent Streamlit dashboard.

Applies minimal, clean overrides to give the app a modern dashboard feel
without breaking Streamlit's built-in layout or accessibility.
"""

import streamlit as st


def apply_custom_styles() -> None:
    """Inject clean dashboard CSS into the Streamlit page."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
                max-width: 1200px;
            }
            .hero-card {
                background: linear-gradient(135deg, #1E293B 0%, #312E81 60%, #4F46E5 100%);
                color: #FFFFFF;
                padding: 1.75rem 2rem;
                border-radius: 14px;
                margin-bottom: 1.25rem;
                box-shadow: 0 10px 25px -12px rgba(15, 23, 42, 0.35);
            }
            .hero-badge {
                display: inline-block;
                font-size: 0.72rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                background: rgba(255, 255, 255, 0.16);
                color: #E0E7FF;
                padding: 0.25rem 0.65rem;
                border-radius: 999px;
                margin-bottom: 0.75rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                margin: 0 0 0.45rem 0;
                line-height: 1.2;
                color: #FFFFFF;
            }
            .hero-subtitle {
                font-size: 0.98rem;
                color: #E2E8F0;
                margin: 0;
                max-width: 720px;
                line-height: 1.5;
            }
            div[data-testid="stMetric"] {
                background-color: #FFFFFF;
                border: 1px solid #E2E8F0;
                padding: 0.95rem 1.1rem;
                border-radius: 12px;
                box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
            }
            .col-chip {
                display: inline-block;
                background: #EEF2FF;
                color: #3730A3;
                border: 1px solid #C7D2FE;
                padding: 0.28rem 0.7rem;
                border-radius: 999px;
                font-size: 0.84rem;
                font-weight: 500;
                margin: 0.2rem 0.25rem 0.2rem 0;
            }
            .sidebar-brand {
                padding: 0.25rem 0 0.75rem 0;
                border-bottom: 1px solid #E2E8F0;
                margin-bottom: 0.75rem;
            }
            .sidebar-brand h2 {
                font-size: 1.15rem;
                font-weight: 700;
                margin: 0;
                color: #0F172A;
            }
            .sidebar-brand p {
                font-size: 0.8rem;
                color: #64748B;
                margin: 0.2rem 0 0 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero_banner() -> None:
    """Render the welcome hero section for Data Analyst Agent."""
    st.markdown(
        """
        <div class="hero-card">
            <span class="hero-badge">University AI Course Project &bull; Phase 2</span>
            <h1 class="hero-title">Data Analyst Agent</h1>
            <p class="hero-subtitle">
                Upload a CSV or Excel dataset to inspect its structure, review data quality,
                and prepare for automated AI-assisted analysis, visualizations, and reporting
                in upcoming phases.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
