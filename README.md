# Chronic Kidney Disease Prediction - Data Analysis and Machine Learning Final Project

Predicting whether a patient has chronic kidney disease from routine clinical and laboratory
measurements, with a full analysis pipeline and an interactive Streamlit application that also
works on any other CSV or Excel file.

**Author:** Ahmed Saad Mohamed
**Course:** Data Analysis and Machine Learning Final Project, 2026/2027
**Dataset:** UCI Machine Learning Repository, Chronic Kidney Disease (id 336), 400 patients x 25 columns

---

## 1. What is in this project

```
ckd_project/
├── app.py                      Streamlit entry point (streamlit run app.py)
├── requirements.txt            Dependencies
├── README.md                   This file
├── data/
│   ├── kidney.csv              The CKD dataset used for the project
│   └── titanic.csv             Second dataset used only to test the app (requirement 6.3)
├── src/
│   ├── config.py               Paths, random seed, shared constants
│   ├── data_loader.py          Reading CSV/Excel, column profiling, target detection
│   ├── cleaning.py             Quality report, whitespace, dtypes, duplicates, outliers, imputation
│   ├── domain_rules.py         Optional clinical plausibility ranges (CKD-specific, off by default)
│   ├── eda.py                  Descriptive statistics, frequencies, group-by, tests, PCA
│   ├── visualization.py        Chart builders used by the notebook and the app
│   ├── preprocessing.py        Leakage-free pipelines (impute / encode / scale / select / resample)
│   ├── modeling.py             Model registry, tuning, evaluation, ensembles, saving
│   ├── reporting.py            CSV/Excel/Markdown/PDF export
│   └── app_sections/           One module per page of the application
├── notebooks/
│   └── CKD_Project_Analysis.ipynb   Full analysis narrative, already executed
├── scripts/
│   ├── run_experiments.py      Reproduces every number in the report
│   ├── test_app.py             Headless test of every app page on both datasets
│   ├── test_second_dataset.py  The requirement 6.3 test, writes reports/second_dataset_test.md
│   └── build_notebook.py       Rebuilds the notebook from its cell sources
├── models/
│   ├── best_model.joblib       The pipeline the app loads for the prediction panel
│   └── model_metadata.json     What the model expects and how it scored
└── reports/
    ├── CKD_Project_Report.pdf  Detailed report
    ├── CKD_Project_Slides.pptx Presentation slides
    ├── CKD_Project_Slides.pdf  Slides as PDF
    ├── model_cv_comparison.csv / model_test_comparison.csv / preprocessing_comparison.csv
    ├── second_dataset_test.md  Result of the requirement 6.3 test
    ├── figures/                Every chart, as PNG
    └── screenshots/            Screenshots of the running application
```

## 2. Install and run

### Windows (local, as required for the demo)

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>. Use the sidebar to upload your own CSV/Excel file or to
pick one of the two bundled datasets.

### Google Colab (notebook)

1. Upload the whole `ckd_project` folder to Colab (or clone the GitHub repository).
2. Open `notebooks/CKD_Project_Analysis.ipynb`.
3. Run all cells. The notebook finds the project root by itself; if `data/kidney.csv` is not next
   to it, it falls back to `kidney.csv` in the working directory, so uploading the CSV alone also
   works.

### Reproduce every number in the report

```bat
python scripts/run_experiments.py        :: writes the CSVs, figures and the saved model
python scripts/test_second_dataset.py    :: the requirement 6.3 test
python scripts/test_app.py               :: drives every app page headlessly on both datasets
```

## 3. The application

| Section | What it does |
|---|---|
| Dashboard | Rows, columns, missing %, duplicates, quality score, class balance, written findings |
| Data Explorer | First/last records, column types, descriptive statistics, frequency tables |
| Data Cleaning | Quality report, whitespace and hidden-tab detection, sentinel strings, dtype conversion, duplicates, high-missing columns, IQR/Z-score outliers, imputation, full cleaning log |
| EDA | Descriptive statistics, frequency distributions, group-by, correlation (Pearson/Spearman/Kendall), Mann-Whitney and chi-square tests with Cramer's V, PCA |
| Visualization | Histogram, count plot, bar, pie, box, scatter, line, correlation heatmap, missing-value map, with row filters and PNG download |
| Data Preprocessing | Choose imputation, encoding, scaling, feature selection and resampling, preview the transformed matrix, see the effect of each choice on the score |
| Machine Learning | Choose target and features, train 7 classifiers + 2 ensembles, tune with GridSearchCV, compare CV and test results, confusion matrix, ROC curve, feature importance, predict on uploaded data |
| Export | Cleaned data (CSV/Excel), metrics (CSV), figures (PNG/ZIP), Markdown report, generated PDF report, trained model |
| Patient prediction (CKD) | Loads the saved model and scores one patient from a clinical form; fails gracefully if the model file is missing |

Every general section works on any uploaded table: nothing is hard-coded to the CKD column names.
Only the last section is dataset-specific, and it is clearly separated.

## 4. Results (all produced by `scripts/run_experiments.py`)

**Data.** 400 patients, 24 features, 1018 of 10000 cells empty (10.2 %), no duplicate rows. Cleaning found a
real problem: the diagnosis was stored as two different strings (`ckd` and `ckd` + a tab
character), and one diabetes value carried the same kind of hidden tab.

**Preprocessing comparison** (10 configurations, 5-fold CV on the training rows):

| Configuration | Logistic Regression | Random Forest |
|---|---|---|
| Baseline (median + one-hot + standard) | 0.9966 | 0.9932 |
| No scaling | 0.9767 | 0.9932 |
| SelectKBest (k = 10) | 0.9832 | 0.9866 |
| KNN imputation | 0.9834 | 0.9866 |

The full table is in `reports/preprocessing_comparison.csv`.

**Models** (5-fold CV, tuned inside the folds; then one pass on the untouched test set):

| Model | Family | CV macro F1 | Test accuracy | Test macro F1 |
|---|---|---|---|---|
| SVM | kernel | 0.9967 | 1.0000 | 1.0000 |
| Logistic Regression | linear | 0.9966 | 1.0000 | 1.0000 |
| Random Forest | bagging ensemble | 0.9932 | 0.9875 | 0.9866 |
| Stacking (LR meta) | ensemble | 0.9932 | 1.0000 | 1.0000 |
| Voting (soft) | ensemble | 0.9899 | 0.9875 | 0.9866 |
| Gradient Boosting | boosting ensemble | 0.9866 | 0.9750 | 0.9730 |
| Decision Tree | tree | 0.9766 | 0.9500 | 0.9459 |
| KNN | instance based | 0.9739 | 0.9750 | 0.9737 |
| Naive Bayes | probabilistic | 0.9612 | 0.9750 | 0.9737 |

The exact numbers above come from `reports/model_cv_comparison.csv` and
`reports/model_test_comparison.csv`; the report and the slides quote the same files.

**Ensemble vs individual.** The best ensemble (Random Forest, 0.9932) does not beat the best single
model (SVM, 0.9967). On 320 training rows the extra variance is not paid back.

**Second dataset (requirement 6.3).** The same code, unchanged, ran on the Titanic table
(891 x 12): target detected automatically, identifier columns dropped, models trained and evaluated
(Logistic Regression 0.827 accuracy / 0.813 macro F1). Details in
`reports/second_dataset_test.md`.

## 5. No data leakage

The single most important design decision in this project:

* every step that learns from the data - imputation, one-hot encoding, scaling, feature selection
  and resampling - lives inside the pipeline;
* the pipeline is what cross-validation fits, so each step is fitted on the training part of the
  fold only;
* the folds themselves are made of the original, unresampled rows;
* the test set is never resampled and is scored once, after the model has been chosen.

Doing the resampling first and cross-validating afterwards would test the model on synthetic rows
whose real parents it has already seen, which inflates the score. That is why the numbers here are
the ones to quote.

## 6. Notes and limitations

* 400 patients is a small dataset and the test set is only 80 rows: one mistake moves the accuracy
  by more than a percentage point.
* The dataset is highly separable, so most models land within a few points of each other and the
  ranking between the top three is inside the noise of the folds.
* The plausibility rules (sodium of 4.5 mEq/L, potassium of 47 mEq/L) are applied only when the
  user ticks that box; the default keeps the values and lets the report show them as suspicious.
* The model is a coursework artefact, not a medical device.
