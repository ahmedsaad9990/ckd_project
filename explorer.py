"""Data Explorer section: preview, structure and descriptive statistics."""
from __future__ import annotations

import streamlit as st

from .. import data_loader, eda
from . import state


def render() -> None:
    """Preview the records and describe every column."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Data Explorer")
    overview = data_loader.dataset_overview(df)
    st.write(
        f"The table has **{overview['rows']:,} rows** and **{overview['columns']} columns**. "
        "Identifiers and free-text columns are excluded from modelling automatically."
    )

    preview_tab, structure_tab, stats_tab, categories_tab = st.tabs(
        ["Preview", "Columns & types", "Descriptive statistics", "Frequency tables"]
    )

    with preview_tab:
        n_rows = st.slider("Rows to show", 5, min(50, max(5, len(df))), 5)
        st.markdown("**First records**")
        st.dataframe(df.head(n_rows))
        st.markdown("**Last records**")
        st.dataframe(df.tail(n_rows))

    with structure_tab:
        types = data_loader.split_column_types(df)
        cols = st.columns(4)
        cols[0].metric("Numeric", len(types["numeric"]))
        cols[1].metric("Categorical", len(types["categorical"]))
        cols[2].metric("Datetime", len(types["datetime"]))
        cols[3].metric("Identifier-like", len(types["id_like"]))
        st.dataframe(data_loader.column_profile(df), hide_index=True)

    with stats_tab:
        stats = eda.descriptive_statistics(df)
        if stats.empty:
            st.info("This dataset has no numeric columns.")
        else:
            st.dataframe(stats, hide_index=True)
            st.caption("Mode is computed on the raw values; the IQR column is the interquartile range (Q3 - Q1).")

    with categories_tab:
        table = eda.categorical_summary(df)
        if table.empty:
            st.info("This dataset has no categorical columns.")
        else:
            st.dataframe(table, hide_index=True)
            column = st.selectbox("Full frequency table for", table["column"].tolist())
            st.dataframe(eda.frequency_table(df, column, normalize=True), hide_index=True)
