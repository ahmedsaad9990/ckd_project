"""Clinical prediction panel.

This is the one dataset-specific screen in the app: it loads the saved CKD model
and asks for the 24 clinical inputs the model was trained on.  It fails softly:
if the model file is missing, unreadable or was trained on different columns, the
page explains what to do instead of raising.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .. import config, modeling
from . import state

#: Human labels and sensible input ranges for the CKD fields (dataset-specific).
FIELD_LABELS: dict[str, tuple[str, float, float, float, str]] = {
    "age": ("Age (years)", 1.0, 100.0, 50.0, "years"),
    "bp": ("Blood pressure (mm Hg)", 40.0, 200.0, 80.0, "mm Hg"),
    "sg": ("Specific gravity", 1.000, 1.030, 1.020, "ratio"),
    "al": ("Albumin (0-5)", 0.0, 5.0, 0.0, "grade"),
    "su": ("Sugar (0-5)", 0.0, 5.0, 0.0, "grade"),
    "rbc": ("Red blood cells", 0, 0, 0, "normal / abnormal"),
    "pc": ("Pus cells", 0, 0, 0, "normal / abnormal"),
    "pcc": ("Pus cell clumps", 0, 0, 0, "present / notpresent"),
    "ba": ("Bacteria", 0, 0, 0, "present / notpresent"),
    "bgr": ("Blood glucose, random (mg/dL)", 20.0, 600.0, 120.0, "mg/dL"),
    "bu": ("Blood urea (mg/dL)", 1.0, 400.0, 40.0, "mg/dL"),
    "sc": ("Serum creatinine (mg/dL)", 0.2, 30.0, 1.2, "mg/dL"),
    "sod": ("Sodium (mEq/L)", 100.0, 170.0, 138.0, "mEq/L"),
    "pot": ("Potassium (mEq/L)", 1.5, 9.0, 4.4, "mEq/L"),
    "hemo": ("Haemoglobin (g/dL)", 3.0, 20.0, 12.5, "g/dL"),
    "pcv": ("Packed cell volume (%)", 5.0, 60.0, 40.0, "%"),
    "wbcc": ("White blood cells (cells/cmm)", 1500.0, 30000.0, 8000.0, "cells/cmm"),
    "rbcc": ("Red blood cells (millions/cmm)", 1.5, 8.5, 4.8, "millions/cmm"),
    "htn": ("Hypertension", 0, 0, 0, "yes / no"),
    "dm": ("Diabetes mellitus", 0, 0, 0, "yes / no"),
    "cad": ("Coronary artery disease", 0, 0, 0, "yes / no"),
    "appet": ("Appetite", 0, 0, 0, "good / poor"),
    "pe": ("Pedal oedema", 0, 0, 0, "yes / no"),
    "ane": ("Anaemia", 0, 0, 0, "yes / no"),
}

CATEGORY_OPTIONS: dict[str, list[str]] = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["notpresent", "present"],
    "ba": ["notpresent", "present"],
    "htn": ["no", "yes"],
    "dm": ["no", "yes"],
    "cad": ["no", "yes"],
    "appet": ["good", "poor"],
    "pe": ["no", "yes"],
    "ane": ["no", "yes"],
}


def _load_saved_model():
    """Load the saved pipeline and its metadata, or return (None, None, reason)."""
    if not config.MODEL_PATH.exists():
        return None, None, "models/best_model.joblib was not found"
    try:
        model = modeling.load_model(config.MODEL_PATH)
        meta = json.loads(config.MODEL_META_PATH.read_text()) if config.MODEL_META_PATH.exists() else {}
        return model, meta, None
    except Exception as error:  # an old or incompatible pickle must not break the app
        return None, None, f"the saved model could not be loaded ({error})"


def render() -> None:
    """Collect the clinical inputs and show the predicted probability of CKD."""
    model, meta, reason = _load_saved_model()
    st.subheader("Patient prediction (CKD)")
    if model is None:
        st.warning(
            f"The prediction panel is unavailable because {reason}. "
            "Run scripts/run_experiments.py (or press 'Save this model for the app' in the Machine Learning section) "
            "and reload this page."
        )
        return

    feature_columns = meta.get("feature_columns") or [c for c in FIELD_LABELS if c in FIELD_LABELS]
    missing_fields = [c for c in feature_columns if c not in FIELD_LABELS]
    if missing_fields:
        st.warning(
            "The saved model expects columns this panel does not know: "
            + ", ".join(missing_fields)
            + ". Train and save a model from the Machine Learning section instead."
        )
        return

    st.caption(
        f"Model: {meta.get('model_name', 'saved model')} - trained on {meta.get('n_train', 'n/a')} patients, "
        f"cross-validated macro F1 = {meta.get('cv_f1_macro_mean', float('nan')):.4f}."
    )

    with st.form("ckd_patient_form"):
        columns = st.columns(4)
        values: dict[str, object] = {}
        for index, column in enumerate(feature_columns):
            label, low, high, default, unit = FIELD_LABELS[column]
            target_column = columns[index % 4]
            if column in CATEGORY_OPTIONS:
                values[column] = target_column.selectbox(f"{label} [{unit}]", CATEGORY_OPTIONS[column])
            else:
                step = 0.001 if high <= 2 else (0.1 if high <= 100 else 1.0)
                values[column] = target_column.number_input(f"{label} [{unit}]", min_value=float(low), max_value=float(high), value=float(default), step=step)
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        st.info("Fill in the clinical values and press Predict. Missing values are handled by the pipeline's imputer.")
        return

    try:
        patient = pd.DataFrame([values])
        prediction = model.predict(patient)[0]
        proba = model.predict_proba(patient)[0]
        classes = list(getattr(model, "classes_", meta.get("classes", [])))
        positive = meta.get("positive_label", "ckd")
        positive_index = classes.index(positive) if positive in classes else len(classes) - 1
        risk = float(proba[positive_index])

        st.markdown(f"### Prediction: **{prediction}**")
        st.metric(f"Probability of {positive}", f"{risk:.1%}")
        st.progress(min(max(risk, 0.0), 1.0))
        if risk >= 0.5:
            st.error("The model classifies this patient as likely to have chronic kidney disease.")
        else:
            st.success("The model classifies this patient as unlikely to have chronic kidney disease.")
        st.caption("This is a coursework model trained on 400 patients; it is not a medical device and must not be used for diagnosis.")
        st.dataframe(patient.T.rename(columns={0: "value"}))
    except Exception as error:
        st.error(f"The model could not score these inputs: {error}")
