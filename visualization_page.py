"""Visualization section: build a chart from any pair of columns, with filters."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import visualization as vz
from . import state

CHART_TYPES = [
    "Histogram",
    "Count plot",
    "Bar chart (aggregated)",
    "Pie chart",
    "Box plot",
    "Scatter plot",
    "Line chart",
    "Correlation heatmap",
    "Missing-value map",
]


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Optional row filters: a numeric range and a category subset."""
    filtered = df
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if numeric:
        column = st.selectbox("Filter on numeric column (optional)", ["none"] + numeric, key="filter_num_col")
        if column != "none":
            low, high = float(df[column].min()), float(df[column].max())
            if low < high:
                chosen = st.slider(f"Keep {column} between", low, high, (low, high), key="filter_num_range")
                filtered = filtered[(filtered[column] >= chosen[0]) & (filtered[column] <= chosen[1])]

    categorical = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() <= 30]
    if categorical:
        column = st.selectbox("Filter on category (optional)", ["none"] + categorical, key="filter_cat_col")
        if column != "none":
            options = df[column].dropna().unique().tolist()
            chosen = st.multiselect(f"Keep {column} in", options, default=options, key="filter_cat_values")
            if chosen:
                filtered = filtered[filtered[column].isin(chosen)]
    return filtered


def render() -> None:
    """Choose a chart type and columns, filter the rows, and draw the chart."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Visualization")
    chart = st.selectbox("Chart type", CHART_TYPES)
    with st.expander("Row filters", expanded=False):
        data = _apply_filters(df)
    st.caption(f"{len(data):,} of {len(df):,} rows selected.")

    numeric = [c for c in data.columns if pd.api.types.is_numeric_dtype(data[c])]
    categorical = [c for c in data.columns if c not in numeric]
    fig = None

    try:
        if chart == "Histogram":
            column = st.selectbox("Numeric column", numeric)
            hue = st.selectbox("Split by (optional)", ["none"] + categorical)
            fig = vz.histogram(data, column, hue=None if hue == "none" else hue)
        elif chart == "Count plot":
            column = st.selectbox("Categorical column", list(data.columns))
            hue = st.selectbox("Split by (optional)", ["none"] + categorical)
            fig = vz.count_plot(data, column, hue=None if hue == "none" else hue)
        elif chart == "Bar chart (aggregated)":
            x = st.selectbox("Group column", list(data.columns))
            y = st.selectbox("Value column", numeric)
            agg = st.selectbox("Aggregation", ["mean", "median", "sum", "count"])
            fig = vz.bar_chart(data, x, y, agg)
        elif chart == "Pie chart":
            column = st.selectbox("Categorical column", categorical or list(data.columns))
            fig = vz.pie_chart(data, column)
        elif chart == "Box plot":
            column = st.selectbox("Numeric column", numeric)
            by = st.selectbox("Group by (optional)", ["none"] + categorical)
            fig = vz.box_plot(data, column, None if by == "none" else by)
        elif chart == "Scatter plot":
            x = st.selectbox("X axis", numeric)
            y = st.selectbox("Y axis", numeric, index=min(1, len(numeric) - 1))
            hue = st.selectbox("Colour by (optional)", ["none"] + categorical)
            fig = vz.scatter_plot(data, x, y, None if hue == "none" else hue)
        elif chart == "Line chart":
            x = st.selectbox("X axis", list(data.columns))
            y = st.selectbox("Y axis", numeric)
            hue = st.selectbox("Colour by (optional)", ["none"] + categorical)
            fig = vz.line_chart(data, x, y, None if hue == "none" else hue)
        elif chart == "Correlation heatmap":
            method = st.selectbox("Method", ["pearson", "spearman"])
            fig = vz.correlation_heatmap(data, method=method)
        elif chart == "Missing-value map":
            fig = vz.missing_heatmap(data)
    except Exception as error:  # a chart that cannot be drawn explains itself instead of crashing the page
        st.error(f"That chart could not be drawn: {error}")
        return

    if fig is not None:
        st.pyplot(fig, clear_figure=True)
        st.download_button(
            "Download this chart (PNG)",
            vz.figure_to_bytes(fig),
            file_name=f"{chart.lower().replace(' ', '_')}.png",
            mime="image/png",
        )
