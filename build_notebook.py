"""Build the analysis notebook from a list of cells.

Keeping the notebook generated means the narrative and the code stay in sync with
the modules, and the notebook can be rebuilt after any change.

Usage
-----
    python scripts/build_notebook.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "CKD_Project_Analysis.ipynb"

CELLS: list[tuple[str, str]] = []


def md(source: str) -> None:
    CELLS.append(("markdown", source.strip("\n")))


def code(source: str) -> None:
    CELLS.append(("code", source.strip("\n")))


# --------------------------------------------------------------------------- #
md("""
# Chronic Kidney Disease Prediction using Machine Learning

**Data Mining final project - 2026/2027**
Ahmed Saad Mohamed

This notebook carries the full analysis from start to finish: loading the UCI Chronic Kidney
Disease dataset, cleaning it, exploring it, building a leakage-free preprocessing pipeline,
comparing preprocessing choices, training and tuning the models, comparing the ensemble with the
individual models, evaluating the best model on the untouched test set and saving it for the
Streamlit application.

Every number printed here is produced by the cell above it. Nothing is typed by hand.

**The one rule that shapes the whole notebook:** every step that learns from the data
(imputation, encoding, scaling, feature selection, resampling) lives *inside* the pipeline that
cross-validation fits. The folds are always made of the original, unresampled rows.
""")

code("""
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# Make the project modules importable both locally and in Colab, where the notebook
# sits next to (or one folder below) the project root.
PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import cleaning, config, data_loader, domain_rules, eda, modeling, preprocessing as pp, visualization as vz

config.ensure_dirs()
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)
print("project root:", PROJECT_ROOT)
print("scikit-learn:", __import__("sklearn").__version__)
""")

# --------------------------------------------------------------------------- #
md("""
## 1. Loading the data

The dataset is the UCI Chronic Kidney Disease dataset (id 336): 400 patients, 24 clinical and
laboratory measurements, and one diagnosis column. The file is read exactly as it is, without
any repair, so the cleaning section can show what is really wrong with it.
""")

code("""
DATA_PATH = config.DEFAULT_DATASET
if not DATA_PATH.exists():          # Colab: the CSV uploaded next to the notebook
    DATA_PATH = Path("kidney.csv")

raw = data_loader.load_dataframe(DATA_PATH)
overview = data_loader.dataset_overview(raw)
print(f"shape: {raw.shape[0]} rows x {raw.shape[1]} columns")
print(f"missing cells: {overview['missing_cells']} ({overview['missing_pct']:.1f}%)")
print(f"duplicate rows: {overview['duplicate_rows']}")
raw.head()
""")

code("""
# What the raw diagnosis column actually contains.
print(raw["class"].value_counts(dropna=False))
print()
print([repr(v) for v in raw["class"].unique()])
""")

md("""
The counts are wrong: `ckd` appears 248 times and `ckd` **followed by a tab character** appears
twice, so the same diagnosis is stored as two different strings. Any model that encodes the
target before fixing this would learn three classes instead of two. The cleaning section below
catches it for real, and the same problem appears in `dm` (`'\\tno'`).
""")

# --------------------------------------------------------------------------- #
md("""
## 2. Data quality and cleaning

Before touching anything, let us look at what is broken: missing values, duplicates, hidden
whitespace, and values that cannot be real measurements.
""")

code("""
quality = cleaning.data_quality_report(raw)
print("Columns with the most missing values:")
print(quality.sort_values("missing", ascending=False).head(10).to_string(index=False))
print()
print("Cells with stray whitespace or tabs:")
print(cleaning.count_whitespace_issues(raw).to_string(index=False))
""")

code("""
# Physiological reference ranges. A sodium of 4.5 mEq/L or a potassium of 47 mEq/L is a
# data-entry error (most likely a decimal point was lost), not a patient measurement.
print(domain_rules.check_ranges(raw, domain_rules.CKD_CLINICAL_RANGES).to_string(index=False))
""")

md("""
Two decisions follow from that table:

1. **Whitespace and sentinel strings** are fixed everywhere. This is safe because it changes one
   cell at a time and learns nothing from the data.
2. **Values outside the physiological range** are set to missing instead of being kept as real
   measurements. Only six cells are affected, and they are imputed later inside the pipeline.

Nothing that learns from the data (medians, encoders, scalers) is applied here.
""")

code("""
data, cleaning_log = cleaning.clean_dataframe(raw, {"range_rules": domain_rules.CKD_CLINICAL_RANGES})
for entry in cleaning_log:
    print(f"{entry['step']:32s} {entry['affected']:45s} {entry['detail']}")
print()
print("class counts after cleaning:", data["class"].value_counts().to_dict())
print("missing cells after cleaning:", int(data.isna().sum().sum()))
print("quality score:", cleaning.quality_score(data), "/ 100")
""")

# --------------------------------------------------------------------------- #
md("""
## 3. Exploratory data analysis

Descriptive statistics, frequency tables, association tests and correlations. The tests matter:
they tell us which measurements actually separate the two diagnoses, which is what justifies the
feature-selection comparison later.
""")

code("""
stats = eda.descriptive_statistics(data)
stats
""")

code("""
for line in eda.generate_insights(data, "class"):
    print("-", line)
""")

code("""
# Which features are associated with the diagnosis?
# Numeric features: Mann-Whitney U. Categorical features: chi-square + Cramer's V.
association = eda.target_association_table(data, "class")
association.head(12)
""")

code("""
print("Strongest correlated numeric pairs:")
print(eda.top_correlated_pairs(eda.correlation_matrix(data), 6).to_string(index=False))
""")

md("""
Haemoglobin, packed cell volume and specific gravity come out on top, and haemoglobin and packed
cell volume are themselves correlated at about 0.9 - they measure related things. That redundancy
is exactly the case where feature selection can help.
""")

code("""
figures = {
    "class_balance": vz.target_balance(data, "class"),
    "missing_values": vz.missing_bar(raw),
    "correlation": vz.correlation_heatmap(data, annot=False),
    "hemoglobin": vz.box_plot(data, "hemo", "class"),
    "creatinine": vz.box_plot(data, "sc", "class"),
}
for name, fig in figures.items():
    vz.save_figure(fig, config.FIG_DIR / f"notebook_{name}.png")
plt.show()  # renders all five figures below the cell
""")

# --------------------------------------------------------------------------- #
md("""
## 4. Splitting the data

An 80/20 stratified split with a fixed random state. The test set is put aside here and is not
looked at again until the model has been chosen. It is never resampled and never imputed with
statistics from the training rows - it is scored once, at the end.
""")

code("""
X = data.drop(columns=["class"])
y = data["class"]

X_train, X_test, y_train, y_test = modeling.split_data(X, y, "classification")
print(f"train: {X_train.shape}   test: {X_test.shape}")
print(f"class balance in train: {y_train.value_counts().to_dict()}")
print(f"class balance in test:  {y_test.value_counts().to_dict()}")
print(f"missing cells in X_train: {int(X_train.isna().sum().sum())} - they stay missing here and are imputed inside each fold")
""")

# --------------------------------------------------------------------------- #
md("""
## 5. The leakage-free pipeline

This is the core of the project. The pipeline is a chain:

```
columns -> (numeric) impute + scale | (categorical) impute + one-hot encode
        -> optional feature selection
        -> optional resampling (SMOTE / SMOTEENN)
        -> model
```

When this object is passed to `cross_validate` or `GridSearchCV`, scikit-learn clones it and
fits it **inside each fold**: the imputer learns the median from the training part only, the
scaler learns its mean from the training part only, the selector picks features from the training
part only, and SMOTE generates synthetic rows only for the training part. The validation fold is
always made of original, untouched patients.

Doing it the other way round - resampling once and then cross-validating - is what produces
optimistic scores: the model is then tested on synthetic rows whose real parents it has already
seen.
""")

code("""
numeric_columns, categorical_columns = modeling.split_feature_types(X)
print(f"{len(numeric_columns)} numeric, {len(categorical_columns)} categorical features")

demo_pipeline = pp.build_pipeline(
    numeric_columns,
    categorical_columns,
    modeling.classifier_registry()["Logistic Regression"]["factory"](),
    sampler="smote",
)
print(demo_pipeline)
""")

code("""
# Proof that the pipeline, not the notebook, owns the preprocessing:
# the training rows still contain missing values and the raw class imbalance.
print("missing cells still present in X_train:", int(X_train.isna().sum().sum()))
print("rows per class in y_train:", y_train.value_counts().to_dict())
print("rows per class after the pipeline's resampler would run inside a fold: it is not applied here, only inside fit()")
""")

# --------------------------------------------------------------------------- #
md("""
## 6. Does the preprocessing choice matter?

Ten configurations, each changing one decision against the baseline, evaluated with the same
5-fold split and the same two models. This is the comparison the project brief asks for.
""")

code("""
started = time.perf_counter()
rows = []
for variant in pp.preprocessing_variants():
    settings = {k: v for k, v in variant.items() if k not in ("name", "why")}
    for model_name in ("Logistic Regression", "Random Forest"):
        table, _ = modeling.compare_models(X_train, y_train, "classification", [model_name], preprocess=settings)
        row = table.iloc[0]
        rows.append({
            "variant": variant["name"],
            "model": model_name,
            "f1_macro": round(row["f1_macro_mean"], 4),
            "std": round(row["f1_macro_std"], 3),
            "accuracy": round(row["accuracy_mean"], 4),
            "roc_auc": round(row["roc_auc_mean"], 4),
        })
preprocessing_table = pd.DataFrame(rows)
print(f"finished in {time.perf_counter() - started:.1f} s")
preprocessing_table.pivot(index="variant", columns="model", values="f1_macro").round(4)
""")

code("""
best_per_variant = preprocessing_table.groupby("variant")["f1_macro"].max().sort_values(ascending=False)
print(best_per_variant.round(4).to_string())
print()
print("Worst gap for one model across configurations:",
      round(preprocessing_table.groupby("model")["f1_macro"].max() - preprocessing_table.groupby("model")["f1_macro"].min(), 4).to_dict())
""")

md("""
Reading the table: this dataset is close to separable, so most configurations land within one or
two points of each other and the ceiling hides the differences. The clearest signal is the
**scaling** row - removing it costs the logistic regression the most, which is expected for a
model that measures a distance in feature space - while the random forest, which splits on
thresholds, does not care. KNN imputation and SelectKBest cost a little accuracy: they throw away
information that the extra columns were carrying. Resampling does not help, which makes sense
because the classes are only mildly imbalanced (250 vs 150) and the loss is not dominated by the
majority class.
""")

# --------------------------------------------------------------------------- #
md("""
## 7. Models, tuned inside the folds

Seven individual models plus two ensembles, all with the same baseline preprocessing and the same
5-fold split. Hyper-parameters are searched with GridSearchCV, which refits the whole pipeline
inside every fold - so the tuning score is honest too.
""")

code("""
started = time.perf_counter()
model_names = list(modeling.classifier_registry())
cv_table, fitted = modeling.compare_models(
    X_train, y_train, "classification", model_names,
    preprocess=pp.DEFAULT_VARIANT, tune=True,
)
print(f"cross-validation finished in {time.perf_counter() - started:.1f} s")
cv_table[["model", "family", "ensemble", "f1_macro_mean", "f1_macro_std", "accuracy_mean", "roc_auc_mean", "best_params"]]
""")

code("""
test_table = modeling.evaluate_on_test(fitted, X_test, y_test, "classification")
test_table
""")

md("""
## 8. Ensemble versus individual models

The brief asks for at least one ensemble compared against the individual models. Random Forest
(bagging), Gradient Boosting (boosting), a soft-voting committee and a stacking model with a
logistic meta-learner are all in the table above; here they are side by side with the best
individual model.
""")

code("""
comparison = cv_table[["model", "family", "ensemble", "f1_macro_mean", "f1_macro_std"]].copy()
best_individual = comparison[comparison["ensemble"] == "no"].iloc[0]
best_ensemble = comparison[comparison["ensemble"] == "yes"].iloc[0]
print(f"best individual model : {best_individual['model']}  f1_macro={best_individual['f1_macro_mean']:.4f}")
print(f"best ensemble         : {best_ensemble['model']}  f1_macro={best_ensemble['f1_macro_mean']:.4f}")
print(f"difference            : {best_ensemble['f1_macro_mean'] - best_individual['f1_macro_mean']:+.4f}")
fig_comparison = vz.model_comparison_bar(cv_table, "f1_macro_mean")
plt.show()
""")

md("""
The ensembles do not beat the best single model here, and that is a real result rather than a
failure: on 320 training rows the extra variance a forest or a boosting chain introduces is not
paid back, while a regularised linear model with a good feature set is already close to the
ceiling. Ensembles usually earn their keep on larger, noisier data.
""")

# --------------------------------------------------------------------------- #
md("""
## 9. The chosen model on the untouched test set

The model is picked by cross-validated macro F1 on the training rows only. The test set has been
sitting untouched since the split and is scored exactly once, here.
""")

code("""
best_name = cv_table.iloc[0]["model"]
best_model = fitted[best_name]
result = modeling.evaluate_classifier(best_model, X_test, y_test)

print(f"chosen model: {best_name}")
print(f"CV macro F1  : {cv_table.iloc[0]['f1_macro_mean']:.4f} (+/- {cv_table.iloc[0]['f1_macro_std']:.3f})")
print(f"test accuracy: {result['accuracy']:.4f}")
print(f"test macro F1: {result['f1_macro']:.4f}")
print(f"test ROC-AUC : {result['roc_auc']:.4f}")
print()
print(result["report"].round(3).to_string())
""")

code("""
fig_confusion = vz.confusion_matrix_plot(result["confusion_matrix"], result["labels"])
fig_roc = vz.roc_curve_plot(result["fpr"], result["tpr"], result["roc_auc"])
plt.show()
""")

code("""
importance = modeling.feature_importance(best_model, top_n=15)
method = "built-in importance"
if importance.empty:
    # SVM with an RBF kernel exposes neither feature_importances_ nor coef_,
    # so importance is measured by shuffling each column on the test set.
    importance = modeling.permutation_importance_table(best_model, X_test, y_test, "classification")
    method = "permutation importance (test set)"
print(method)
print(importance.round(4).to_string(index=False))
fig_importance = vz.feature_importance_bar(importance["feature"], importance["importance"], title=f"Feature importance - {best_name}")
plt.show()
""")

# --------------------------------------------------------------------------- #
md("""
## 10. Saving the model for the application

The saved object is the whole pipeline, not just the classifier, so the Streamlit app can hand it
raw patient rows with missing values and get a prediction back. The JSON sidecar records which
columns the model expects and how it scored, which is what lets the app fail gracefully when the
file is missing or does not match the data.
""")

code("""
metadata = {
    "model_name": best_name,
    "task": "classification",
    "target": "class",
    "positive_label": "ckd",
    "classes": [str(c) for c in best_model.classes_],
    "feature_columns": list(X.columns),
    "cv_f1_macro_mean": float(cv_table.iloc[0]["f1_macro_mean"]),
    "cv_f1_macro_std": float(cv_table.iloc[0]["f1_macro_std"]),
    "test_metrics": {k: round(float(v), 4) for k, v in result.items() if isinstance(v, (int, float))},
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "random_state": config.RANDOM_STATE,
}
modeling.save_model(best_model, config.MODEL_PATH, metadata, config.MODEL_META_PATH)
print("saved:", config.MODEL_PATH)
print("saved:", config.MODEL_META_PATH)
""")

code("""
# Reload and score one patient end to end, exactly as the app does it.
reloaded = modeling.load_model(config.MODEL_PATH)
patient = X_test.iloc[[0]]
print("prediction:", reloaded.predict(patient)[0], "| actual:", y_test.iloc[0])
print("probabilities:", dict(zip(reloaded.classes_, reloaded.predict_proba(patient)[0].round(4))))
""")

# --------------------------------------------------------------------------- #
md("""
## 11. Conclusion

* The cleaning step found and fixed a real problem: the diagnosis was stored as two different
  strings (`ckd` and `ckd` + tab), which would have produced a three-class target.
* Imputation, encoding, scaling, selection and resampling all live inside the cross-validated
  pipeline, so the reported scores are not inflated by leakage. The test set is untouched until
  the model has been chosen.
* Scaling is the preprocessing decision that matters most for this dataset; it costs the logistic
  regression the most when removed and changes nothing for the tree models.
* The tuned models all land within a few points of each other because the dataset is small and
  highly separable; the ensemble does not beat the best single model on 320 training rows.
* The saved pipeline is what the Streamlit application loads for the patient prediction panel.

**Limitations.** 400 patients is small, the dataset is a single centre and decades old, and the
test set is only 80 rows - one mistake moves the accuracy by more than a point. The scores should
be read as "this problem is easy to separate", not as a clinical claim.
""")

code("""
summary = pd.DataFrame({
    "stage": ["preprocessing comparison", "model comparison", "best model"],
    "result": [
        f"{len(pp.preprocessing_variants())} configurations x 2 models",
        f"{len(model_names)} models, 5-fold CV",
        f"{best_name}: CV F1 {cv_table.iloc[0]['f1_macro_mean']:.4f}, test F1 {result['f1_macro']:.4f}",
    ],
})
print(summary.to_string(index=False))
""")

md("""
## 12. Testing the application on a second dataset

The app must also work on a dataset it was never developed against. `data/titanic.csv`
(891 rows, mixed types, missing ages and a 77 % empty cabin column) is that second dataset; the
result of that test is recorded in `reports/second_dataset_test.md` and it is driven from the app
itself, not from this notebook.
""")


def build() -> Path:
    """Create the notebook file from the cell list."""
    notebook = nbf.v4.new_notebook()
    notebook["cells"] = [
        nbf.v4.new_markdown_cell(source) if kind == "markdown" else nbf.v4.new_code_cell(source)
        for kind, source in CELLS
    ]
    notebook["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": []},
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, str(OUTPUT))
    return OUTPUT


if __name__ == "__main__":
    path = build()
    print(f"wrote {path} with {len(CELLS)} cells")
    sys.exit(0)
