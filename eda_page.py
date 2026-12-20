"""Exploratory Data Analysis section: statistics, grouping, correlation, tests."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import eda, visualization as vz
from . import state


def render() -> None:
    """Run the descriptive, bivariate and multivariate analysis on demand."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Exploratory Data Analysis")
    target = st.selectbox(
        "Analysis target",
        list(df.columns),
        index=list(df.columns).index(st.session_state["target"]) if st.session_state.get("target") in df.columns else len(df.columns) - 1,
        key="eda_target",
    )

    stats_tab, freq_tab, group_tab, corr_tab, test_tab, multi_tab = st.tabs(
        ["Descriptive", "Frequencies", "Group by", "Correlation", "Statistical tests", "Multivariate"]
    )

    with stats_tab:
        st.dataframe(eda.descriptive_statistics(df), hide_index=True)
        st.markdown("**Written findings**")
        for line in eda.generate_insights(df, target):
            st.markdown(f"- {line}")

    with freq_tab:
        column = st.selectbox("Column", list(df.columns), key="eda_freq_col")
        st.dataframe(eda.frequency_table(df, column, normalize=True), hide_index=True)

    with group_tab:
        group_cols = st.multiselect("Group by", [c for c in df.columns if df[c].nunique() <= 30], default=[target] if df[target].nunique() <= 30 else [])
        value_cols = st.multiselect("Values", [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])], default=[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][:2])
        aggregation = st.selectbox("Aggregation", ["mean", "median", "sum", "count", "std"])
        table = eda.groupby_summary(df, group_cols, value_cols, aggregation)
        if table.empty:
            st.info("Pick at least one grouping column and one numeric value column.")
        else:
            st.dataframe(table, hide_index=True)

    with corr_tab:
        method = st.selectbox("Correlation method", ["pearson", "spearman", "kendall"])
        corr = eda.correlation_matrix(df, method)
        if corr.empty:
            st.info("At least two numeric columns are needed.")
        else:
            st.pyplot(vz.correlation_heatmap(df, method=method, annot=len(corr) <= 12), clear_figure=True)
            st.markdown("**Strongest pairs**")
            st.dataframe(eda.top_correlated_pairs(corr, 10), hide_index=True)
            if target in df.columns and pd.api.types.is_numeric_dtype(df[target]):
                st.markdown(f"**Correlation with {target}**")
                st.dataframe(eda.correlation_with_target(df, target).rename("correlation"))

    with test_tab:
        st.caption("Numeric features are compared across the target groups with the Mann-Whitney U test; categorical features with a chi-square test and Cramer's V.")
        if df[target].nunique() != 2:
            st.info("These tests need a target with exactly two classes.")
        else:
            st.dataframe(eda.target_association_table(df, target), hide_index=True)

    with multi_tab:
        variance = eda.pca_explained_variance(df)
        if variance.empty:
            st.info("At least two numeric columns are needed for PCA.")
        else:
            st.dataframe(variance, hide_index=True)
            st.caption(f"The first {len(variance)} components explain {variance['cumulative_%'].iloc[-1]:.1f} % of the variance of the numeric block.")
            st.dataframe(eda.correlation_matrix(df).round(2))
