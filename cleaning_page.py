"""Data Cleaning section: inspect quality, choose operations, apply them."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import cleaning, domain_rules, reporting
from . import state


def render() -> None:
    """Show the quality report, let the user pick cleaning steps, apply them."""
    raw = st.session_state.get("raw_df")
    if raw is None or raw.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Data Cleaning")
    report = cleaning.data_quality_report(raw)
    whitespace = cleaning.count_whitespace_issues(raw)

    top = st.columns(4)
    top[0].metric("Missing cells", int(raw.isna().sum().sum()))
    top[1].metric("Duplicate rows", int(raw.duplicated().sum()))
    top[2].metric("Columns with stray whitespace", len(whitespace))
    top[3].metric("Quality score", f"{cleaning.quality_score(raw):.0f}/100")

    with st.expander("Data quality report (every column)", expanded=True):
        st.dataframe(report, hide_index=True)
        if not whitespace.empty:
            st.warning("Hidden whitespace or tab characters were found in these columns:")
            st.dataframe(whitespace, hide_index=True)

    st.markdown("### Cleaning operations")
    left, right = st.columns(2)
    with left:
        do_tokens = st.checkbox("Treat sentinel strings as missing (?, N/A, -, null ...)", value=True)
        do_whitespace = st.checkbox("Strip whitespace, tabs and repeated spaces", value=True)
        do_case = st.checkbox("Lower-case low-cardinality text values", value=True)
        do_numeric = st.checkbox("Convert numeric-looking text columns", value=True)
        do_duplicates = st.checkbox("Remove duplicate rows", value=True)
    with right:
        drop_missing = st.slider("Drop columns missing more than (%)", 0, 100, 0, 5, help="0 disables the step")
        outlier_columns = st.multiselect("Outlier columns (numeric)", [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c])])
        outlier_method = st.selectbox("Outlier rule", ["iqr", "zscore"])
        outlier_action = st.selectbox("Outlier treatment", ["flag", "clip", "remove"])

    clinical = [c for c in raw.columns if c in domain_rules.CKD_CLINICAL_RANGES]
    use_ranges = st.checkbox(
        f"Apply clinical plausibility rules ({len(clinical)} matching columns, CKD reference ranges)",
        value=False,
        help="Values outside a physiological range (for example a sodium of 4.5 mEq/L) are set to missing instead of being kept as real measurements.",
    )

    fill_missing = st.checkbox("Fill missing values now (for exploration and export only)", value=False)
    if fill_missing:
        st.warning(
            "This fills the table you see and export. The machine-learning page always imputes inside the "
            "cross-validation folds, so filling here does not leak into the model."
        )
        fill_cols = st.columns(2)
        numeric_strategy = fill_cols[0].selectbox("Numeric fill", ["median", "mean", "zero"])
        categorical_strategy = fill_cols[1].selectbox("Categorical fill", ["mode", "constant"])

    if st.button("Apply cleaning", type="primary"):
        options = {
            "replace_missing_tokens": do_tokens,
            "strip_whitespace": do_whitespace,
            "normalise_case": do_case,
            "coerce_numeric": do_numeric,
            "drop_duplicates": do_duplicates,
            "drop_high_missing": (drop_missing / 100) if drop_missing else None,
            "range_rules": domain_rules.CKD_CLINICAL_RANGES if use_ranges else None,
            "outliers": {"columns": outlier_columns, "method": outlier_method, "action": outlier_action} if outlier_columns else None,
            "impute": {"numeric": numeric_strategy, "categorical": categorical_strategy} if fill_missing else None,
        }
        cleaned, log = cleaning.clean_dataframe(raw, options)
        st.session_state["clean_df"] = cleaned
        st.session_state["cleaning_log"] = log
        st.session_state["trained"] = None
        st.success(f"Cleaning applied: {cleaned.shape[0]} rows x {cleaned.shape[1]} columns.")

    cleaned = st.session_state.get("clean_df")
    log = st.session_state.get("cleaning_log") or []
    if log:
        st.markdown("### What changed")
        st.dataframe(pd.DataFrame(log), hide_index=True)
        before, after = st.columns(2)
        before.metric("Missing cells (before)", int(raw.isna().sum().sum()))
        after.metric("Missing cells (after)", int(cleaned.isna().sum().sum()))
        st.metric("Quality score (after)", f"{cleaning.quality_score(cleaned):.0f}/100")

        st.download_button(
            "Download cleaned CSV",
            reporting.df_to_csv_bytes(cleaned),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
        )
