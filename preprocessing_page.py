"""Data Preprocessing section: configure the pipeline and preview its output."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import config, data_loader, modeling, preprocessing as pp, visualization as vz
from . import state


def render() -> None:
    """Choose imputation, encoding, scaling, selection and resampling."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Data Preprocessing")
    st.caption(
        "These settings build the pipeline used for modelling. Every step that learns from data "
        "(imputation, encoding, scaling, selection, resampling) is fitted inside the cross-validation folds."
    )

    target = st.selectbox(
        "Target column",
        list(df.columns),
        index=list(df.columns).index(st.session_state["target"]) if st.session_state.get("target") in df.columns else len(df.columns) - 1,
        key="prep_target",
    )
    features = [c for c in df.columns if c != target and c not in data_loader.split_column_types(df)["id_like"]]
    numeric, categorical = modeling.split_feature_types(df[features])

    col1, col2, col3 = st.columns(3)
    with col1:
        num_impute = st.selectbox("Numeric imputation", list(pp.NUMERIC_IMPUTERS), help="median is robust to the skewed clinical measurements; knn uses the 5 nearest complete rows")
        cat_impute = st.selectbox("Categorical imputation", list(pp.CAT_IMPUTERS))
    with col2:
        scaling = st.selectbox("Scaling", list(pp.SCALERS))
        encoding = st.selectbox("Encoding", list(pp.ENCODERS))
    with col3:
        selector = st.selectbox("Feature selection", list(pp.SELECTORS))
        selector_k = st.slider("Keep k features", 3, max(4, len(features)), min(10, max(4, len(features))), disabled=selector != "kbest")
        sampler = st.selectbox("Imbalance handling", list(pp.SAMPLERS))

    st.markdown(f"**{len(features)} features**: {len(numeric)} numeric, {len(categorical)} categorical.")
    st.code(
        f"columns -> impute({num_impute}) + scale({scaling}) | impute({cat_impute}) + encode({encoding})\n"
        f"        -> select({selector}{'' if selector != 'kbest' else f', k={selector_k}'})\n"
        f"        -> resample({sampler})\n        -> model",
        language="text",
    )

    if st.button("Preview the transformed data", type="primary"):
        try:
            task = data_loader.infer_task_type(df[target])
            pipeline = pp.build_pipeline(
                numeric,
                categorical,
                modeling.registry(task)[modeling.default_models(task)[0]]["factory"](),
                num_impute=num_impute,
                cat_impute=cat_impute,
                scaling=scaling,
                encoding=encoding,
                selector=selector,
                selector_k=selector_k,
                sampler=sampler,
                task=task,
            )
            pipeline.fit(df[features], df[target])
            preview = pp.transform_preview(pipeline, df[features], max_rows=8)
            st.success(f"The transformed matrix has {preview.shape[1]} columns (from {len(features)} original features).")
            st.dataframe(preview.round(3))
            st.session_state["preprocess_config"] = {
                "num_impute": num_impute,
                "cat_impute": cat_impute,
                "scaling": scaling,
                "encoding": encoding,
                "selector": selector,
                "selector_k": selector_k,
                "sampler": sampler,
                "class_weight": False,
            }
        except Exception as error:
            st.error(f"The pipeline could not be fitted with these settings: {error}")

    st.markdown("### Effect of preprocessing on model performance")
    st.caption("Same data, same folds, same model - only the preprocessing changes. Numbers come from the saved experiment (scripts/run_experiments.py).")
    comparison_path = config.REPORT_DIR / "preprocessing_comparison.csv"
    if comparison_path.exists():
        table = pd.read_csv(comparison_path)
        st.dataframe(table[["variant", "model", "f1_macro_mean", "f1_macro_std", "accuracy_mean", "roc_auc_mean"]], hide_index=True)
        st.pyplot(
            vz.model_comparison_bar(
                table.loc[table["model"] == "Logistic Regression", ["variant", "f1_macro_mean", "f1_macro_std"]].rename(columns={"variant": "model"}),
                "f1_macro_mean",
            ),
            clear_figure=True,
        )
    else:
        st.info("Run scripts/run_experiments.py to generate the comparison table.")
