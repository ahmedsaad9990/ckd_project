"""Model registry, tuning, evaluation, ensembles and persistence.

Design notes
------------
* Every function receives an already-built *pipeline* (see
  :mod:`src.preprocessing`), never a bare estimator, so preprocessing is always
  fitted inside the fold being evaluated.
* Cross-validation runs on the original rows only.  Resampling, when selected,
  happens inside the pipeline, on the training part of each fold.
* Metrics are returned as plain dictionaries / dataframes so they can be shown in
  the app, written to CSV and quoted in the report without retyping numbers.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor, StackingClassifier, VotingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, KFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from . import config, preprocessing as pp


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def classifier_registry(random_state: int = config.RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """The classification models offered by the project.

    ``grid`` holds the hyper-parameters tuned by GridSearchCV; an empty grid
    means the model is used with its defaults (Naive Bayes has nothing worth
    tuning on 400 rows).  ``ensemble`` marks models that combine other models.
    """
    return {
        "Logistic Regression": {
            "factory": lambda: LogisticRegression(max_iter=5000, random_state=random_state),
            "grid": {"model__C": [0.01, 0.1, 1, 10]},
            "family": "linear",
            "ensemble": False,
            "needs_scaling": True,
        },
        "Decision Tree": {
            "factory": lambda: DecisionTreeClassifier(random_state=random_state),
            "grid": {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 3, 5]},
            "family": "tree",
            "ensemble": False,
            "needs_scaling": False,
        },
        "Random Forest": {
            "factory": lambda: RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=1),
            "grid": {"model__max_depth": [None, 5, 10], "model__min_samples_leaf": [1, 2]},
            "family": "bagging ensemble",
            "ensemble": True,
            "needs_scaling": False,
        },
        "SVM": {
            "factory": lambda: SVC(probability=True, random_state=random_state),
            "grid": {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01]},
            "family": "kernel",
            "ensemble": False,
            "needs_scaling": True,
        },
        "KNN": {
            "factory": lambda: KNeighborsClassifier(),
            "grid": {"model__n_neighbors": [3, 5, 7, 11], "model__weights": ["uniform", "distance"]},
            "family": "instance based",
            "ensemble": False,
            "needs_scaling": True,
        },
        "Naive Bayes": {
            "factory": lambda: GaussianNB(),
            "grid": {},
            "family": "probabilistic",
            "ensemble": False,
            "needs_scaling": False,
        },
        "Gradient Boosting": {
            "factory": lambda: GradientBoostingClassifier(random_state=random_state),
            "grid": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]},
            "family": "boosting ensemble",
            "ensemble": True,
            "needs_scaling": False,
        },
        "Voting (soft)": {
            "factory": lambda: VotingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=5000, random_state=random_state)),
                    ("rf", RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=1)),
                    ("gb", GradientBoostingClassifier(random_state=random_state)),
                ],
                voting="soft",
            ),
            "grid": {},
            "family": "ensemble - voting",
            "ensemble": True,
            "needs_scaling": True,
        },
        "Stacking (LR meta)": {
            "factory": lambda: StackingClassifier(
                estimators=[
                    ("lr", LogisticRegression(max_iter=5000, random_state=random_state)),
                    ("rf", RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=1)),
                    ("knn", KNeighborsClassifier()),
                ],
                final_estimator=LogisticRegression(max_iter=5000, random_state=random_state),
                cv=5,
                n_jobs=1,
            ),
            "grid": {},
            "family": "ensemble - stacking",
            "ensemble": True,
            "needs_scaling": True,
        },
    }


def regressor_registry(random_state: int = config.RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Regression models, used when the chosen target is continuous."""
    return {
        "Linear Regression": {
            "factory": lambda: LinearRegression(),
            "grid": {},
            "family": "linear",
            "ensemble": False,
        },
        "Decision Tree Regressor": {
            "factory": lambda: DecisionTreeRegressor(random_state=random_state),
            "grid": {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 3]},
            "family": "tree",
            "ensemble": False,
        },
        "Random Forest Regressor": {
            "factory": lambda: RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=1),
            "grid": {"model__max_depth": [None, 5, 10]},
            "family": "bagging ensemble",
            "ensemble": True,
        },
        "Gradient Boosting Regressor": {
            "factory": lambda: GradientBoostingRegressor(random_state=random_state),
            "grid": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1]},
            "family": "boosting ensemble",
            "ensemble": True,
        },
        "KNN Regressor": {
            "factory": lambda: KNeighborsRegressor(),
            "grid": {"model__n_neighbors": [3, 5, 7, 11]},
            "family": "instance based",
            "ensemble": False,
        },
        "SVR": {
            "factory": lambda: SVR(),
            "grid": {"model__C": [0.1, 1, 10]},
            "family": "kernel",
            "ensemble": False,
        },
    }


def registry(task: str, random_state: int = config.RANDOM_STATE) -> dict[str, dict[str, Any]]:
    """Return the registry that matches the task type."""
    return classifier_registry(random_state) if task == "classification" else regressor_registry(random_state)


def default_models(task: str) -> list[str]:
    """A small, fast default selection for the app (the full list is offered too)."""
    return ["Logistic Regression", "Decision Tree", "Random Forest"] if task == "classification" else ["Linear Regression", "Random Forest Regressor"]


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def split_data(X: pd.DataFrame, y: pd.Series, task: str, test_size: float = config.TEST_SIZE, random_state: int = config.RANDOM_STATE):
    """Train/test split.  Stratified for classification, plain shuffle for regression.

    The test set is set aside once and never resampled, which is what makes the
    test score the honest one.
    """
    stratify = y if task == "classification" else None
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)


def make_cv(task: str, folds: int = config.CV_FOLDS, random_state: int = config.RANDOM_STATE):
    """Stratified folds for classification, plain K-fold for regression."""
    if task == "classification":
        return StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    return KFold(n_splits=folds, shuffle=True, random_state=random_state)


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def evaluate_classifier(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """All classification metrics the requirements list, in one dictionary."""
    y_pred = model.predict(X_test)
    labels = sorted(pd.Series(y_test).dropna().unique().tolist(), key=str)

    result: dict[str, Any] = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels),
        "labels": [str(l) for l in labels],
        "report": pd.DataFrame(classification_report(y_test, y_pred, output_dict=True, zero_division=0)).transpose(),
        "y_pred": y_pred,
    }

    # ROC-AUC needs scores, not labels.  The positive class is taken from the
    # fitted estimator so that the curve always describes the same class, even
    # when the labels are strings such as 'ckd' / 'notckd'.
    try:
        proba = model.predict_proba(X_test)
        classes = list(getattr(model, "classes_", labels))
        if len(classes) == 2:
            positive = classes[1]
            y_binary = (pd.Series(y_test).to_numpy() == positive).astype(int)
            result["roc_auc"] = roc_auc_score(y_binary, proba[:, 1])
            result["fpr"], result["tpr"], _ = roc_curve(y_binary, proba[:, 1])
            result["positive_label"] = str(positive)
        else:
            from sklearn.preprocessing import LabelEncoder

            encoder = LabelEncoder().fit(classes)
            y_index = encoder.transform(pd.Series(y_test).astype(str))
            result["roc_auc"] = roc_auc_score(y_index, proba, multi_class="ovr", average="macro")
        result["y_score"] = proba
    except Exception:  # models without predict_proba, or a single-class test set
        result["roc_auc"] = float("nan")

    return result


def evaluate_regressor(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """MAE, MSE, RMSE and R^2 for a regression model."""
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    return {
        "mae": mean_absolute_error(y_test, y_pred),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(y_test, y_pred),
        "y_pred": y_pred,
    }


def cross_validate_pipeline(pipeline, X: pd.DataFrame, y: pd.Series, task: str, folds: int = config.CV_FOLDS, random_state: int = config.RANDOM_STATE) -> dict[str, float]:
    """Cross-validate a pipeline on original rows and return mean/std of each metric.

    The pipeline carries its own imputation, encoding, scaling, selection and
    optional resampling, so each fold is scored on data it has never seen.
    """
    if task == "classification":
        scoring = {"accuracy": "accuracy", "precision_macro": "precision_macro", "recall_macro": "recall_macro", "f1_macro": "f1_macro", "roc_auc": "roc_auc"}
    else:
        scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}

    scores = cross_validate(
        pipeline,
        X,
        y,
        cv=make_cv(task, folds, random_state),
        scoring=scoring,
        n_jobs=1,
        error_score=np.nan,
    )
    summary: dict[str, float] = {}
    for metric in scoring:
        values = scores[f"test_{metric}"]
        if metric in ("mae", "rmse"):  # sklearn returns them negated
            values = -values
        summary[f"{metric}_mean"] = float(np.nanmean(values))
        summary[f"{metric}_std"] = float(np.nanstd(values))
    summary["fit_time_mean"] = float(np.nanmean(scores["fit_time"]))
    return summary


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def tune_pipeline(
    pipeline,
    param_grid: dict[str, list],
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    folds: int = config.CV_FOLDS,
    random_state: int = config.RANDOM_STATE,
    n_jobs: int = 1,
):
    """Grid-search the pipeline's hyper-parameters inside cross-validation.

    Because the pipeline owns the preprocessing, GridSearchCV refits the
    imputer/encoder/scaler (and the resampler, if any) inside every fold, which
    is what prevents the leakage the earlier version of this project had.
    """
    scoring = "f1_macro" if task == "classification" else "r2"
    if not param_grid:
        return pipeline, {}, float("nan")
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=make_cv(task, folds, random_state),
        n_jobs=n_jobs,
        refit=True,
        error_score=np.nan,
    )
    search.fit(X, y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def fit_model(pipeline, X_train: pd.DataFrame, y_train: pd.Series):
    """Fit a pipeline on training rows and return it with the wall-clock time."""
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    return pipeline, time.perf_counter() - start


def compare_models(
    X: pd.DataFrame,
    y: pd.Series,
    task: str,
    model_names: list[str],
    *,
    preprocess: dict[str, Any] | None = None,
    folds: int = config.CV_FOLDS,
    tune: bool = False,
    random_state: int = config.RANDOM_STATE,
    progress=None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Cross-validate several models on identical folds and return a comparison table.

    Parameters
    ----------
    preprocess : dict, optional
        Any key of :data:`src.preprocessing.DEFAULT_VARIANT`.
    tune : bool
        When True each model is grid-searched inside the cross-validation first.
    progress : callable, optional
        Called as ``progress(name, index, total)`` so a UI can show a progress bar.

    Returns
    -------
    (table, fitted) : the comparison dataframe and a dict of fitted pipelines
        (fitted on the full training data passed in).
    """
    cfg = {**pp.DEFAULT_VARIANT, **(preprocess or {})}
    specs = registry(task, random_state)
    numeric, categorical = split_feature_types(X)

    rows, fitted = [], {}
    for index, name in enumerate(model_names, start=1):
        if progress:
            progress(name, index, len(model_names))
        spec = specs[name]
        estimator = spec["factory"]()
        if cfg.get("class_weight") and hasattr(estimator, "get_params") and "class_weight" in estimator.get_params():
            estimator.set_params(class_weight="balanced")

        pipeline = pp.build_pipeline(
            numeric,
            categorical,
            estimator,
            num_impute=cfg["num_impute"],
            cat_impute=cfg["cat_impute"],
            scaling=cfg["scaling"],
            encoding=cfg["encoding"],
            selector=cfg["selector"],
            selector_k=cfg["selector_k"],
            sampler=cfg["sampler"],
            task=task,
            random_state=random_state,
        )

        if tune and spec["grid"]:
            pipeline, best_params, best_score = tune_pipeline(pipeline, spec["grid"], X, y, task, folds, random_state)
        else:
            best_params, best_score = {}, float("nan")

        summary = cross_validate_pipeline(pipeline, X, y, task, folds, random_state)
        row = {
            "model": name,
            "family": spec["family"],
            "ensemble": "yes" if spec["ensemble"] else "no",
            **{k: round(v, 4) for k, v in summary.items()},
            "best_params": json.dumps(best_params) if best_params else "",
            "grid_best_score": round(best_score, 4) if best_score == best_score else np.nan,
        }
        rows.append(row)

        final, fit_seconds = fit_model(clone(pipeline), X, y)
        fitted[name] = final
        rows[-1]["fit_seconds"] = round(fit_seconds, 2)

    table = pd.DataFrame(rows).sort_values("f1_macro_mean" if task == "classification" else "r2_mean", ascending=False).reset_index(drop=True)
    return table, fitted


def split_feature_types(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Numeric and categorical column names of a feature frame."""
    numeric = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical = [c for c in X.columns if c not in numeric]
    return numeric, categorical


def evaluate_on_test(fitted: dict[str, Any], X_test: pd.DataFrame, y_test: pd.Series, task: str) -> pd.DataFrame:
    """Score every fitted model once on the untouched test set."""
    rows = []
    for name, model in fitted.items():
        if task == "classification":
            result = evaluate_classifier(model, X_test, y_test)
            rows.append(
                {
                    "model": name,
                    "accuracy": round(result["accuracy"], 4),
                    "precision_macro": round(result["precision_macro"], 4),
                    "recall_macro": round(result["recall_macro"], 4),
                    "f1_macro": round(result["f1_macro"], 4),
                    "f1_weighted": round(result["f1_weighted"], 4),
                    "roc_auc": round(result["roc_auc"], 4) if result["roc_auc"] == result["roc_auc"] else np.nan,
                }
            )
        else:
            result = evaluate_regressor(model, X_test, y_test)
            rows.append({"model": name, "mae": round(result["mae"], 4), "rmse": round(result["rmse"], 4), "r2": round(result["r2"], 4)})
    sort_key = "f1_macro" if task == "classification" else "r2"
    return pd.DataFrame(rows).sort_values(sort_key, ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Feature importance
# --------------------------------------------------------------------------- #
def feature_importance(model, top_n: int = 20) -> pd.DataFrame:
    """Importance of the features that reach the estimator.

    Tree ensembles expose ``feature_importances_``; linear models expose signed
    coefficients (their absolute value is used for ranking).  Returns an empty
    frame for models that expose neither.
    """
    names = pp.get_feature_names(model)
    estimator = model.named_steps.get("model") if hasattr(model, "named_steps") else model
    if estimator is None:
        return pd.DataFrame()

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_)
        values = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return pd.DataFrame()

    if len(names) != len(values):
        names = [f"feature_{i}" for i in range(len(values))]
    table = pd.DataFrame({"feature": names, "importance": values})
    return table.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def permutation_importance_table(model, X: pd.DataFrame, y: pd.Series, task: str = "classification", n_repeats: int = 10, top_n: int = 15) -> pd.DataFrame:
    """Model-agnostic feature importance: shuffle one column at a time and measure the drop.

    Needed for models that expose neither ``feature_importances_`` nor ``coef_``
    (for example an SVM with an RBF kernel).  It is computed on the rows passed in,
    so call it with the test set when the model has already been fitted.
    """
    from sklearn.inspection import permutation_importance

    scoring = "f1_macro" if task == "classification" else "r2"
    result = permutation_importance(model, X, y, scoring=scoring, n_repeats=n_repeats, random_state=config.RANDOM_STATE)
    table = pd.DataFrame(
        {
            "feature": list(X.columns),
            "importance": result.importances_mean,
            "std": result.importances_std,
        }
    )
    return table.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Persistence and prediction
# --------------------------------------------------------------------------- #
def save_model(model, path: str | Path, metadata: dict[str, Any] | None = None, meta_path: str | Path | None = None) -> Path:
    """Persist a fitted pipeline with joblib, plus an optional JSON sidecar.

    The sidecar records what the model expects (feature columns, classes, metrics)
    so the app can check a model against new data before calling ``predict``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    if metadata is not None and meta_path is not None:
        meta_path = Path(meta_path)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
    return path


def load_model(path: str | Path = config.MODEL_PATH):
    """Load a pipeline saved by :func:`save_model`."""
    return joblib.load(Path(path))


def predict_dataframe(model, data: pd.DataFrame, feature_columns: list[str], task: str = "classification") -> pd.DataFrame:
    """Predict on a raw dataframe, aligning it to the columns the model was fitted on.

    Columns that are missing from the new data are added as NaN so the pipeline's
    imputer can fill them; extra columns are ignored.  This is what lets the app
    score an uploaded file that is not perfectly identical to the training data.
    """
    aligned = pd.DataFrame(index=data.index)
    for column in feature_columns:
        aligned[column] = data[column] if column in data.columns else np.nan

    out = data.copy()
    out["prediction"] = model.predict(aligned)
    if task == "classification":
        try:
            proba = model.predict_proba(aligned)
            for index, label in enumerate(model.classes_):
                out[f"probability_{label}"] = proba[:, index]
        except Exception:
            pass
    return out
