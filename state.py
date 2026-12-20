"""Shared Streamlit session state.

Keeping the state in one module means every page reads the same dataframe and the
same trained models, and a page can be re-run without losing the work done in
another one.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from .. import cleaning, config, data_loader


DEFAULTS: dict[str, Any] = {
    "raw_df": None,
    "clean_df": None,
    "cleaning_log": [],
    "data_name": "",
    "target": None,
    "task": "classification",
    "trained": None,
    "saved_model_name": None,
}


def init_state() -> None:
    """Create the keys the app relies on, once per session."""
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def load_into_state(df: pd.DataFrame, name: str) -> None:
    """Store a freshly loaded dataset and reset everything derived from it.

    Only the cell-level, learning-free cleaning is applied on load (whitespace,
    sentinel strings, case, type coercion, duplicate rows), so the app opens on a
    table that is already readable.  The Data Cleaning page still starts from the
    raw file and can apply the full set of operations, including the ones that
    need a decision (plausibility rules, outliers, imputation).
    """
    basic, log = cleaning.clean_dataframe(df, {})
    st.session_state["raw_df"] = df
    st.session_state["clean_df"] = basic
    st.session_state["cleaning_log"] = log
    st.session_state["data_name"] = name
    guess = data_loader.detect_target_candidate(df)
    st.session_state["target"] = guess
    st.session_state["task"] = data_loader.infer_task_type(df[guess]) if guess else "classification"
    st.session_state["trained"] = None
    st.session_state["saved_model_name"] = None


def get_data() -> pd.DataFrame:
    """The working dataframe: the cleaned one when cleaning has been applied."""
    if st.session_state["clean_df"] is not None:
        return st.session_state["clean_df"]
    return st.session_state["raw_df"]


def sidebar_data_source() -> None:
    """Draw the uploader and the built-in dataset picker, and load the choice.

    Two bundled datasets ship with the project: the CKD data the model was built
    on, and a second one (Titanic) used only to prove the app works on data it
    was never developed against.
    """
    st.sidebar.header("Data source")
    uploaded = st.sidebar.file_uploader("Upload a CSV or Excel file", type=["csv", "tsv", "txt", "xlsx", "xls", "json"])

    builtin_files = sorted(p.name for p in config.DATA_DIR.glob("*.csv"))
    builtin = st.sidebar.selectbox(
        "Built-in dataset",
        builtin_files or [config.DEFAULT_DATASET.name],
        index=0,
        help="kidney.csv is the CKD dataset used for the model; titanic.csv is the second dataset used to test the app.",
    )
    use_builtin = st.sidebar.checkbox("Use a built-in dataset", value=uploaded is None)

    if uploaded is not None:
        if st.session_state["data_name"] != uploaded.name:
            try:
                frame = data_loader.load_dataframe(uploaded, uploaded.name)
                load_into_state(frame, uploaded.name)
                st.sidebar.success(f"Loaded {uploaded.name} - {frame.shape[0]} rows x {frame.shape[1]} columns")
            except Exception as error:  # a broken file must not take the app down
                st.sidebar.error(f"Could not read that file: {error}")
    elif use_builtin:
        path = config.DATA_DIR / builtin
        if path.exists() and st.session_state["data_name"] != path.name:
            frame = data_loader.load_dataframe(path)
            load_into_state(frame, path.name)
            st.sidebar.caption(f"{path.name}: {frame.shape[0]} rows x {frame.shape[1]} columns")

    if st.sidebar.button("Reload / reset data"):
        st.session_state["raw_df"] = None
        st.session_state["clean_df"] = None
        st.session_state["data_name"] = ""
        st.rerun()


def target_selector(label: str = "Target column") -> str | None:
    """A select box of the columns, defaulting to the detected target."""
    df = get_data()
    if df is None or df.empty:
        return None
    columns = list(df.columns)
    default = st.session_state.get("target")
    index = columns.index(default) if default in columns else len(columns) - 1
    chosen = st.selectbox(label, columns, index=index, key=f"target_selector_{label}")
    st.session_state["target"] = chosen
    st.session_state["task"] = data_loader.infer_task_type(df[chosen])
    return chosen
