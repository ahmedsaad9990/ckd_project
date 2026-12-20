"""Streamlit application entry point.

Run it with::

    streamlit run app.py

The app is dataset-independent: upload any CSV or Excel file and the Dashboard,
Explorer, Cleaning, EDA, Visualization, Preprocessing, Machine Learning and
Export sections adapt to it.  Only the "Patient prediction" panel is specific to
the CKD model that ships with the project.
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Data Analysis App - CKD Project", page_icon="🩺", layout="wide")

from src import config  # noqa: E402
from src.app_sections import (  # noqa: E402
    cleaning_page,
    dashboard,
    eda_page,
    explorer,
    export_page,
    ml_page,
    prediction_page,
    preprocessing_page,
    state,
    visualization_page,
)

SECTIONS = {
    "Dashboard": dashboard.render,
    "Data Explorer": explorer.render,
    "Data Cleaning": cleaning_page.render,
    "EDA": eda_page.render,
    "Visualization": visualization_page.render,
    "Data Preprocessing": preprocessing_page.render,
    "Machine Learning": ml_page.render,
    "Export": export_page.render,
    "Patient prediction (CKD)": prediction_page.render,
}


def main() -> None:
    """Draw the sidebar and the selected section."""
    config.ensure_dirs()
    state.init_state()

    st.sidebar.title("Data Analysis App")
    st.sidebar.caption("Chronic Kidney Disease project - Data Mining 2026/2027")
    state.sidebar_data_source()
    st.sidebar.divider()
    # Deep links: app.py?section=Machine%20Learning opens that section directly.
    requested = st.query_params.get("section")
    default_index = list(SECTIONS).index(requested) if requested in SECTIONS else 0
    choice = st.sidebar.radio("Section", list(SECTIONS), index=default_index, key="nav_section")
    st.sidebar.divider()
    st.sidebar.caption("Built with Streamlit, scikit-learn and imbalanced-learn.")

    SECTIONS[choice]()


if __name__ == "__main__":
    main()
