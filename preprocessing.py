"""Leakage-free preprocessing pipelines.

The one rule this module exists to enforce: **every step that learns from data
is fitted inside the cross-validation folds**.  Imputation, encoding, scaling,
feature selection and resampling therefore all live inside the pipeline object
that is handed to the cross-validator, never on the full training set.

The pipeline used for modelling is an ``imblearn.pipeline.Pipeline`` so that a
resampler (SMOTE, SMOTEENN) can sit between the preprocessing and the estimator
and is applied only to the training part of each fold.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, VarianceThreshold, chi2, f_classif, f_regression, mutual_info_classif
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler

from . import config

NUMERIC_IMPUTERS = ("median", "mean", "knn", "constant")
CAT_IMPUTERS = ("most_frequent", "constant")
SCALERS = ("standard", "minmax", "robust", "none")
ENCODERS = ("onehot", "ordinal")
SELECTORS = ("none", "kbest", "variance")
SAMPLERS = ("none", "smote", "smoteenn", "random_over")


# --------------------------------------------------------------------------- #
# Pieces
# --------------------------------------------------------------------------- #
def build_numeric_transformer(strategy: str = "median", scaling: str = "standard") -> Pipeline | str:
    """Imputer (+ scaler) for the numeric block.

    ``knn`` uses :class:`KNNImputer`, which fills a missing cell from its nearest
    complete rows instead of from a single global statistic.
    """
    if strategy == "knn":
        steps: list[tuple[str, Any]] = [("imputer", KNNImputer(n_neighbors=5, keep_empty_features=True))]
    else:
        steps = [("imputer", SimpleImputer(strategy=strategy, keep_empty_features=True))]

    scaler = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "none": "passthrough",
    }[scaling]
    steps.append(("scaler", scaler))
    return Pipeline(steps)


def build_categorical_transformer(strategy: str = "most_frequent", encoding: str = "onehot") -> Pipeline:
    """Imputer + encoder for the categorical block.

    One-hot encoding is the default because the categories here are nominal.
    Ordinal encoding is offered for comparison, and unknown categories at
    prediction time are mapped to a dedicated value instead of raising.
    """
    encoder = (
        OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if encoding == "onehot"
        else OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    )
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy=strategy, missing_values=np.nan, keep_empty_features=True)),
            ("encoder", encoder),
        ]
    )


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
    num_impute: str = "median",
    cat_impute: str = "most_frequent",
    scaling: str = "standard",
    encoding: str = "onehot",
) -> ColumnTransformer:
    """Column-wise preprocessing: numeric and categorical blocks side by side."""
    transformers = []
    if numeric_columns:
        transformers.append(("num", build_numeric_transformer(num_impute, scaling), numeric_columns))
    if categorical_columns:
        transformers.append(("cat", build_categorical_transformer(cat_impute, encoding), categorical_columns))
    if not transformers:
        raise ValueError("No usable feature columns were found.")
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def build_selector(kind: str = "none", k: int = 10, task: str = "classification"):
    """Feature selection applied after the column transformer.

    ``kbest`` keeps the ``k`` features with the strongest univariate relationship
    with the target.  ``mutual_info`` is used for classification and
    ``f_regression`` for regression; both tolerate negative values, unlike chi2.
    """
    if kind == "none":
        return "passthrough"
    if kind == "variance":
        return VarianceThreshold(threshold=0.0)
    score_func = mutual_info_classif if task == "classification" else f_regression
    return SelectKBest(score_func=score_func, k=k)


def build_sampler(name: str = "none", random_state: int = config.RANDOM_STATE):
    """Return the resampler object, or ``None`` for no resampling."""
    if name == "smote":
        return SMOTE(random_state=random_state, k_neighbors=3)
    if name == "smoteenn":
        return SMOTEENN(random_state=random_state, smote=SMOTE(random_state=random_state, k_neighbors=3))
    if name == "random_over":
        return RandomOverSampler(random_state=random_state)
    return None


def build_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
    estimator,
    *,
    num_impute: str = "median",
    cat_impute: str = "most_frequent",
    scaling: str = "standard",
    encoding: str = "onehot",
    selector: str = "none",
    selector_k: int = 10,
    sampler: str = "none",
    task: str = "classification",
    random_state: int = config.RANDOM_STATE,
):
    """Assemble the full model pipeline: columns -> selection -> (resampling) -> model.

    The steps are kept flat on purpose: ``imblearn.pipeline.Pipeline`` refuses a
    nested pipeline as an intermediate step, and a flat chain also makes the
    order of operations obvious when the object is printed.

    The returned object is what gets cross-validated, tuned and finally fitted, so
    the order above is the order in which the data flows *inside each fold*.
    """
    columns = build_preprocessor(numeric_columns, categorical_columns, num_impute, cat_impute, scaling, encoding)
    steps = [("columns", columns), ("select", build_selector(selector, selector_k, task))]

    sampler_obj = build_sampler(sampler, random_state)
    if sampler_obj is None:
        steps.append(("model", estimator))
        return Pipeline(steps)

    steps.append(("sampler", sampler_obj))
    steps.append(("model", estimator))
    return ImbPipeline(steps)


# --------------------------------------------------------------------------- #
# Inspection helpers
# --------------------------------------------------------------------------- #
def get_feature_names(pipeline) -> list[str]:
    """Names of the columns that reach the estimator, after selection.

    Handy for feature importance and for showing the transformed matrix in the
    app.  Returns an empty list when the pipeline has not been fitted yet.
    """
    columns = pipeline.named_steps.get("columns")
    if columns is None:
        return []
    try:
        names = list(columns.get_feature_names_out())
    except Exception:  # pragma: no cover - only when the transformer is unfitted
        return []

    selector = pipeline.named_steps.get("select")
    if selector is not None and hasattr(selector, "get_support"):
        try:
            support = selector.get_support()
            names = [n for n, keep in zip(names, support) if keep]
        except Exception:  # pragma: no cover
            pass
    return names


def transform_preview(pipeline, X: pd.DataFrame, max_rows: int = 10) -> pd.DataFrame:
    """The transformed feature matrix for a few rows, for the preprocessing page."""
    columns = pipeline.named_steps["columns"]
    matrix = columns.transform(X.head(max_rows))
    selector = pipeline.named_steps.get("select")
    if selector is not None and hasattr(selector, "transform"):
        matrix = selector.transform(matrix)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    names = get_feature_names(pipeline)
    if len(names) != matrix.shape[1]:
        names = [f"feature_{i}" for i in range(matrix.shape[1])]
    return pd.DataFrame(matrix, columns=names, index=X.head(max_rows).index)


# --------------------------------------------------------------------------- #
# Preprocessing variants compared in the report
# --------------------------------------------------------------------------- #
DEFAULT_VARIANT: dict[str, Any] = {
    "num_impute": "median",
    "cat_impute": "most_frequent",
    "scaling": "standard",
    "encoding": "onehot",
    "selector": "none",
    "selector_k": 10,
    "sampler": "none",
    "class_weight": False,
}


def preprocessing_variants() -> list[dict[str, Any]]:
    """The preprocessing configurations compared in the experiment.

    Each entry changes exactly one decision relative to the baseline, so the
    effect of that decision on the score can be read off the comparison table.
    """
    base = dict(DEFAULT_VARIANT)
    variants = [
        {"name": "1. Baseline (median + one-hot + standard)", **base, "why": "Reference configuration: median imputation, most-frequent fill for categories, one-hot encoding, standard scaling."},
        {"name": "2. Mean imputation", **{**base, "num_impute": "mean"}, "why": "Mean is the classic default, but it is pulled by the skewed clinical measurements."},
        {"name": "3. KNN imputation", **{**base, "num_impute": "knn"}, "why": "Fills a missing measurement from the 5 most similar patients instead of one global statistic."},
        {"name": "4. MinMax scaling", **{**base, "scaling": "minmax"}, "why": "Squashes every feature to [0, 1]; shows how sensitive each model is to the scaler choice."},
        {"name": "5. No scaling", **{**base, "scaling": "none"}, "why": "Raw units. Distance- and margin-based models should suffer here."},
        {"name": "6. Ordinal encoding", **{**base, "encoding": "ordinal"}, "why": "One column per category instead of k columns; cheaper, but invents an order."},
        {"name": "7. SelectKBest (k=10)", **{**base, "selector": "kbest", "selector_k": 10}, "why": "Keeps the 10 features with the highest mutual information with the target."},
        {"name": "8. Class weights", **{**base, "class_weight": True}, "why": "Balances the loss instead of the data; keeps every original row."},
        {"name": "9. SMOTE", **{**base, "sampler": "smote"}, "why": "Synthetic minority rows generated inside each training fold."},
        {"name": "10. SMOTEENN", **{**base, "sampler": "smoteenn"}, "why": "SMOTE followed by edited-nearest-neighbour cleaning of noisy rows."},
    ]
    return variants
