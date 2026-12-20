"""Machine Learning section: train, compare, inspect and save models."""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from .. import config, data_loader, modeling, preprocessing as pp, reporting, visualization as vz
from . import state


def _train(df: pd.DataFrame, target: str, features: list[str], task: str, options: dict) -> dict:
    """Run the whole training routine and return everything the page displays."""
    started = time.perf_counter()
    data = df[features + [target]].dropna(subset=[target])
    X, y = data[features], data[target]
    X_train, X_test, y_train, y_test = modeling.split_data(X, y, task, test_size=options["test_size"])

    cv_table, fitted = modeling.compare_models(
        X_train,
        y_train,
        task,
        options["models"],
        preprocess=options["preprocess"],
        folds=options["folds"],
        tune=options["tune"],
    )
    test_table = modeling.evaluate_on_test(fitted, X_test, y_test, task)
    best_name = cv_table.iloc[0]["model"]
    best_model = fitted[best_name]
    result = modeling.evaluate_classifier(best_model, X_test, y_test) if task == "classification" else modeling.evaluate_regressor(best_model, X_test, y_test)

    return {
        "cv_table": cv_table,
        "test_table": test_table,
        "fitted": fitted,
        "best_name": best_name,
        "result": result,
        "task": task,
        "target": target,
        "features": features,
        "y_test": y_test,
        "X_test": X_test,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "seconds": time.perf_counter() - started,
    }


def _show_classification(trained: dict) -> None:
    """Metrics, confusion matrix, ROC curve, report and feature importance."""
    result = trained["result"]
    columns = st.columns(4)
    columns[0].metric("Accuracy", f"{result['accuracy']:.4f}")
    columns[1].metric("Precision (macro)", f"{result['precision_macro']:.4f}")
    columns[2].metric("Recall (macro)", f"{result['recall_macro']:.4f}")
    columns[3].metric("F1 (macro)", f"{result['f1_macro']:.4f}")
    if result["roc_auc"] == result["roc_auc"]:
        st.metric("ROC-AUC", f"{result['roc_auc']:.4f}")

    left, right = st.columns(2)
    with left:
        st.pyplot(vz.confusion_matrix_plot(result["confusion_matrix"], result["labels"]), clear_figure=True)
    with right:
        if "fpr" in result:
            st.pyplot(vz.roc_curve_plot(result["fpr"], result["tpr"], result["roc_auc"]), clear_figure=True)
    st.markdown("**Classification report**")
    st.dataframe(result["report"].round(3))

    importance = modeling.feature_importance(trained["fitted"][trained["best_name"]], top_n=15)
    if importance.empty:
        importance = modeling.permutation_importance_table(
            trained["fitted"][trained["best_name"]], trained["X_test"], trained["y_test"], "classification"
        )
    if not importance.empty:
        st.markdown("**Most important features**")
        st.pyplot(
            vz.feature_importance_bar(importance["feature"], importance["importance"], title=f"Feature importance - {trained['best_name']}"),
            clear_figure=True,
        )
        st.dataframe(importance, hide_index=True)


def _show_regression(trained: dict) -> None:
    """Regression metrics and a predicted-versus-actual chart."""
    result = trained["result"]
    columns = st.columns(4)
    columns[0].metric("MAE", f"{result['mae']:.3f}")
    columns[1].metric("RMSE", f"{result['rmse']:.3f}")
    columns[2].metric("MSE", f"{result['mse']:.3f}")
    columns[3].metric("R2", f"{result['r2']:.3f}")

    frame = pd.DataFrame({"actual": list(trained["y_test"]), "predicted": list(result["y_pred"])})
    st.scatter_chart(frame, x="actual", y="predicted")


def render() -> None:
    """Configure, train and inspect the models on the current dataset."""
    df = state.get_data()
    if df is None or df.empty:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Machine Learning")
    target = st.selectbox(
        "Target column",
        list(df.columns),
        index=list(df.columns).index(st.session_state["target"]) if st.session_state.get("target") in df.columns else len(df.columns) - 1,
        key="ml_target",
    )
    task = data_loader.infer_task_type(df[target])
    override = st.radio("Problem type", ["auto", "classification", "regression"], horizontal=True, index=0)
    if override != "auto":
        task = override
    st.caption(f"Detected problem type: **{task}**. Distinct target values: {df[target].nunique()}.")

    types = data_loader.split_column_types(df)
    default_features = [c for c in df.columns if c != target and c not in types["id_like"]]
    features = st.multiselect("Features", [c for c in df.columns if c != target], default=default_features)

    registry = modeling.registry(task)
    left, right = st.columns(2)
    with left:
        models = st.multiselect("Models", list(registry), default=[m for m in modeling.default_models(task) if m in registry])
        test_size = st.slider("Test size", 0.1, 0.4, config.TEST_SIZE, 0.05)
        folds = st.slider("Cross-validation folds", 3, 10, config.CV_FOLDS)
    with right:
        tune = st.checkbox("Tune hyper-parameters with GridSearchCV", value=False, help="Slower, but searches the grid inside the same folds")
        sampler = st.selectbox("Imbalance handling", list(pp.SAMPLERS))
        class_weight = st.checkbox("Use class weights", value=False)

    if st.button("Train models", type="primary", disabled=not models or not features):
        with st.spinner("Training ..."):
            trained = _train(
                df,
                target,
                features,
                task,
                {
                    "models": models,
                    "test_size": test_size,
                    "folds": folds,
                    "tune": tune,
                    "preprocess": {**pp.DEFAULT_VARIANT, "sampler": sampler, "class_weight": class_weight},
                },
            )
        st.session_state["trained"] = trained
        st.success(f"Trained {len(models)} model(s) in {trained['seconds']:.1f} s.")

    trained = st.session_state.get("trained")
    if not trained:
        st.info(
            "Choose the models and press Train models. Cross-validation runs on the original rows; "
            "imputation, encoding, scaling and resampling happen inside each fold."
        )
        return

    st.markdown(f"### Cross-validation on {trained['n_train']} training rows")
    st.dataframe(trained["cv_table"], hide_index=True)
    metric = "f1_macro_mean" if trained["task"] == "classification" else "r2_mean"
    st.pyplot(vz.model_comparison_bar(trained["cv_table"], metric), clear_figure=True)

    st.markdown(f"### Test set ({trained['n_test']} rows, never used for training or selection)")
    st.dataframe(trained["test_table"], hide_index=True)

    st.markdown(f"### Best model - {trained['best_name']}")
    if trained["task"] == "classification":
        _show_classification(trained)
    else:
        _show_regression(trained)

    st.download_button(
        "Download these results (CSV)",
        reporting.df_to_csv_bytes(trained["test_table"]),
        file_name="model_results.csv",
        mime="text/csv",
    )

    if st.button("Save this model for the app"):
        metadata = {
            "model_name": trained["best_name"],
            "task": trained["task"],
            "target": trained["target"],
            "classes": [str(c) for c in getattr(trained["fitted"][trained["best_name"]], "classes_", [])],
            "feature_columns": trained["features"],
            "cv_f1_macro_mean": float(trained["cv_table"].iloc[0][metric]),
        }
        modeling.save_model(
            trained["fitted"][trained["best_name"]],
            config.MODEL_DIR / "session_best_model.joblib",
            metadata,
            config.MODEL_DIR / "session_best_model.json",
        )
        st.success(f"Saved to models/session_best_model.joblib ({trained['best_name']}).")

    st.markdown("### Predict on new data")
    uploaded = st.file_uploader("Upload a CSV with the same feature columns", type=["csv", "xlsx"], key="ml_predict_upload")
    if uploaded is not None:
        try:
            new_data = data_loader.load_dataframe(uploaded, uploaded.name)
            predictions = modeling.predict_dataframe(trained["fitted"][trained["best_name"]], new_data, trained["features"], trained["task"])
            st.dataframe(predictions.head(50))
            st.download_button("Download predictions (CSV)", reporting.df_to_csv_bytes(predictions), file_name="predictions.csv", mime="text/csv")
        except Exception as error:
            st.error(f"Prediction failed: {error}")
