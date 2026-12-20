"""Run the full experiment suite and write every result to ``reports/``.

Usage
-----
    python scripts/run_experiments.py

What it produces
----------------
* ``reports/preprocessing_comparison.csv``  - the 10 preprocessing variants
* ``reports/model_cv_comparison.csv``       - 5-fold CV of every model
* ``reports/model_test_comparison.csv``     - one-shot test scores
* ``reports/best_model_summary.json``       - the chosen model and its metrics
* ``reports/figures/*.png``                 - the charts used in the report
* ``models/best_model.joblib``              - the model the app loads
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import cleaning, config, data_loader, domain_rules, eda, modeling, preprocessing as pp, visualization as vz  # noqa: E402


def log(message: str) -> None:
    """Print a timestamped progress line."""
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def main() -> None:
    started = time.perf_counter()
    config.ensure_dirs()

    # ------------------------------------------------------------------ data
    log("Loading and cleaning the CKD dataset")
    raw = data_loader.load_dataframe(config.DEFAULT_DATASET)
    data, cleaning_log = cleaning.clean_dataframe(raw, {"range_rules": domain_rules.CKD_CLINICAL_RANGES})
    for entry in cleaning_log:
        print(f"    - {entry['step']}: {entry['affected']}")

    target = config.CKD_TARGET
    X = data.drop(columns=[target])
    y = data[target]
    print(f"    shape={data.shape}  classes={y.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = modeling.split_data(X, y, "classification")
    print(f"    train={X_train.shape}  test={X_test.shape}")
    print(f"    missing in X_train: {int(X_train.isna().sum().sum())} cells (imputed inside each fold)")

    # ------------------------------------------- preprocessing comparison
    log("Comparing preprocessing variants (5-fold CV on training rows)")
    variants = pp.preprocessing_variants()
    rows = []
    for variant in variants:
        for model_name in ("Logistic Regression", "Random Forest"):
            cfg = {k: v for k, v in variant.items() if k not in ("name", "why")}
            table, _ = modeling.compare_models(X_train, y_train, "classification", [model_name], preprocess=cfg)
            row = table.iloc[0].to_dict()
            rows.append(
                {
                    "variant": variant["name"],
                    "why": variant["why"],
                    "model": model_name,
                    "f1_macro_mean": row["f1_macro_mean"],
                    "f1_macro_std": row["f1_macro_std"],
                    "accuracy_mean": row["accuracy_mean"],
                    "roc_auc_mean": row["roc_auc_mean"],
                    "fit_seconds": row["fit_seconds"],
                }
            )
            print(f"    {variant['name'][:38]:38s} {model_name:20s} f1_macro={row['f1_macro_mean']:.4f} (+/-{row['f1_macro_std']:.3f})")
    prep_table = pd.DataFrame(rows)
    prep_table.to_csv(config.REPORT_DIR / "preprocessing_comparison.csv", index=False)

    # ------------------------------------------------------ model comparison
    log("Cross-validating all models with tuning (this is the slow part)")
    model_names = list(modeling.classifier_registry())
    cv_table, fitted = modeling.compare_models(
        X_train,
        y_train,
        "classification",
        model_names,
        preprocess=pp.DEFAULT_VARIANT,
        tune=True,
        progress=lambda name, i, n: print(f"    [{i}/{n}] {name}", flush=True),
    )
    cv_table.to_csv(config.REPORT_DIR / "model_cv_comparison.csv", index=False)
    print(cv_table[["model", "family", "ensemble", "f1_macro_mean", "f1_macro_std", "accuracy_mean", "roc_auc_mean", "best_params"]].to_string(index=False))

    # --------------------------------------------------------- test scoring
    log("Scoring every model once on the untouched test set")
    test_table = modeling.evaluate_on_test(fitted, X_test, y_test, "classification")
    test_table.to_csv(config.REPORT_DIR / "model_test_comparison.csv", index=False)
    print(test_table.to_string(index=False))

    # ---------------------------------------------------------- best model
    best_name = cv_table.iloc[0]["model"]
    best_model = fitted[best_name]
    best_result = modeling.evaluate_classifier(best_model, X_test, y_test)
    log(f"Best model by CV macro-F1: {best_name}")

    importance = modeling.feature_importance(best_model, top_n=15)
    if importance.empty:
        importance = modeling.permutation_importance_table(best_model, X_test, y_test, "classification")
    if not importance.empty:
        importance.to_csv(config.REPORT_DIR / "best_model_feature_importance.csv", index=False)

    metadata = {
        "model_name": best_name,
        "task": "classification",
        "target": target,
        "positive_label": config.CKD_POSITIVE_LABEL,
        "classes": [str(c) for c in best_model.classes_],
        "feature_columns": list(X.columns),
        "numeric_columns": modeling.split_feature_types(X)[0],
        "categorical_columns": modeling.split_feature_types(X)[1],
        "preprocessing": pp.DEFAULT_VARIANT,
        "cv_f1_macro_mean": float(cv_table.iloc[0]["f1_macro_mean"]),
        "cv_f1_macro_std": float(cv_table.iloc[0]["f1_macro_std"]),
        "test_metrics": {k: round(float(v), 4) for k, v in best_result.items() if isinstance(v, (int, float))},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": config.RANDOM_STATE,
    }
    modeling.save_model(best_model, config.MODEL_PATH, metadata, config.MODEL_META_PATH)
    (config.REPORT_DIR / "best_model_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # ------------------------------------------------------------- figures
    log("Saving figures")
    plt.close("all")
    figures = {
        "01_class_balance": vz.target_balance(data, target),
        "02_missing_values": vz.missing_bar(raw),
        "03_correlation_heatmap": vz.correlation_heatmap(data, annot=False),
        "04_hemoglobin_by_class": vz.box_plot(data, "hemo", target),
        "05_creatinine_by_class": vz.box_plot(data, "sc", target),
        "06_age_distribution": vz.histogram(data, "age", hue=target),
        "07_model_cv_comparison": vz.model_comparison_bar(cv_table, "f1_macro_mean"),
        "08_confusion_matrix": vz.confusion_matrix_plot(best_result["confusion_matrix"], best_result["labels"]),
        "09_preprocessing_effect": vz.model_comparison_bar(
            prep_table.loc[prep_table["model"] == "Logistic Regression", ["variant", "f1_macro_mean", "f1_macro_std"]].rename(columns={"variant": "model"}),
            "f1_macro_mean",
        ),
    }
    if "fpr" in best_result:
        figures["10_roc_curve"] = vz.roc_curve_plot(best_result["fpr"], best_result["tpr"], best_result["roc_auc"])
    if not importance.empty:
        figures["11_feature_importance"] = vz.feature_importance_bar(importance["feature"], importance["importance"], title=f"Feature importance - {best_name}")
    for name, fig in figures.items():
        vz.save_figure(fig, config.FIG_DIR / f"{name}.png")
        plt.close(fig)
    print(f"    saved {len(figures)} figures to {config.FIG_DIR}")

    elapsed = time.perf_counter() - started
    print(f"\nTotal wall time: {elapsed:.1f} s ({elapsed / 60:.2f} min)")
    print(f"Best: {best_name}  CV f1_macro={metadata['cv_f1_macro_mean']:.4f}  test f1_macro={metadata['test_metrics']['f1_macro']:.4f}  test accuracy={metadata['test_metrics']['accuracy']:.4f}")
    print(best_result["report"].round(3).to_string())


if __name__ == "__main__":
    main()
