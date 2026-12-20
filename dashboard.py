"""Dashboard section: the one-screen summary of the loaded dataset."""
from __future__ import annotations

import streamlit as st

from .. import cleaning, data_loader, eda, visualization as vz
from . import state


def render() -> None:
    """Show key indicators, the target balance and the main quality problems."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    overview = data_loader.dataset_overview(df)
    score = cleaning.quality_score(df)

    st.subheader(f"Dashboard - {st.session_state['data_name']}")
    first, second, third, fourth, fifth = st.columns(5)
    first.metric("Rows", f"{overview['rows']:,}")
    second.metric("Columns", overview["columns"])
    third.metric("Missing cells", f"{overview['missing_pct']:.1f} %")
    fourth.metric("Duplicate rows", overview["duplicate_rows"])
    fifth.metric("Quality score", f"{score:.0f}/100", help="70 % completeness + 20 % uniqueness + 10 % free of stray whitespace")

    st.caption(
        f"{overview['numeric_columns']} numeric columns, {overview['categorical_columns']} categorical columns, "
        f"{overview['id_like_columns']} identifier-like columns. Memory: {overview['memory_mb']:.2f} MB."
    )

    left, right = st.columns([1, 1])
    target = st.session_state.get("target")
    with left:
        if target and target in df.columns:
            st.pyplot(vz.target_balance(df, target), clear_figure=True)
        else:
            st.info("No target column detected, so the class balance cannot be drawn.")
    with right:
        st.markdown("**What the data says**")
        for line in eda.generate_insights(df, target):
            st.markdown(f"- {line}")

    st.markdown("**Columns with the most missing values**")
    st.dataframe(data_loader.missing_summary(df).head(8), hide_index=True)
