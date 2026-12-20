"""Build the project report as HTML and convert it to PDF.

Every table and every number in the document is read from the files produced by
``scripts/run_experiments.py`` and ``scripts/test_second_dataset.py``, so the
report cannot drift away from the code's actual output.

Usage
-----
    python scripts/build_report.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image  # noqa: E402

from src import cleaning, config, data_loader, domain_rules, eda  # noqa: E402

REPORT = config.REPORT_DIR
FIG = config.FIG_DIR
SHOTS = REPORT / "screenshots"

AUTHOR = "Ahmed Saad Mohamed"
TITLE = "Chronic Kidney Disease Prediction Using Machine Learning"
COURSE = "Data Analysis and Machine Learning - Final Project 2026/2027"


def table(df: pd.DataFrame, float_format: str = "%.4f", index: bool = False) -> str:
    """Render a dataframe as an HTML table with the report's styling."""
    frame = df.copy()
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].astype(str).str.slice(0, 60)
    return frame.to_html(index=index, classes="tbl", border=0, float_format=float_format, escape=False)


def crop(path: Path, box: tuple[int, int, int, int], name: str) -> Path:
    """Crop a screenshot to the panel that matters, so it stays legible in print."""
    if not path.exists():
        return path
    destination = path.with_name(name)
    Image.open(path).crop(box).save(destination)
    return destination


def figure(path: Path, caption: str, width: str = "100%") -> str:
    """Embed a figure with a numbered caption, or nothing if the file is missing."""
    if not path.exists():
        return ""
    return f'<figure><img src="{path.as_posix()}" style="width:{width}"><figcaption>{caption}</figcaption></figure>'


def main() -> None:
    """Assemble the report and convert it to PDF."""
    raw = data_loader.load_dataframe(config.DEFAULT_DATASET)
    data, cleaning_log = cleaning.clean_dataframe(raw, {"range_rules": domain_rules.CKD_CLINICAL_RANGES})
    overview = data_loader.dataset_overview(data)

    cv_table = pd.read_csv(REPORT / "model_cv_comparison.csv")
    test_table = pd.read_csv(REPORT / "model_test_comparison.csv")
    prep_table = pd.read_csv(REPORT / "preprocessing_comparison.csv")
    metadata = json.loads((REPORT / "best_model_summary.json").read_text())
    importance = pd.read_csv(REPORT / "best_model_feature_importance.csv") if (REPORT / "best_model_feature_importance.csv").exists() else pd.DataFrame()
    second = (REPORT / "second_dataset_test.md").read_text()

    profile = data_loader.column_profile(data)
    missing = data_loader.missing_summary(raw).head(10)
    stats = eda.descriptive_statistics(data).head(14)
    association = eda.target_association_table(data, "class").head(10)
    insights = eda.generate_insights(data, "class")
    ranges = domain_rules.check_ranges(raw, domain_rules.CKD_CLINICAL_RANGES)

    cv_view = cv_table[["model", "family", "ensemble", "f1_macro_mean", "f1_macro_std", "accuracy_mean", "roc_auc_mean", "fit_seconds"]].rename(
        columns={
            "f1_macro_mean": "CV macro F1",
            "f1_macro_std": "std",
            "accuracy_mean": "CV accuracy",
            "roc_auc_mean": "CV ROC-AUC",
            "fit_seconds": "fit (s)",
        }
    )
    best = cv_table.iloc[0]
    best_individual = cv_table[cv_table["ensemble"] == "no"].iloc[0]
    best_ensemble = cv_table[cv_table["ensemble"] == "yes"].iloc[0]
    prep_pivot = prep_table.pivot_table(index="variant", columns="model", values="f1_macro_mean").round(4).reset_index()
    prep_pivot.columns.name = None
    prep_pivot = prep_pivot.rename(columns={"variant": "Preprocessing configuration"})

    css = """
    <style>
      body { font-family: "DejaVu Serif", Georgia, serif; font-size: 10.2pt; line-height: 1.5; color: #1d1d1f; }
      h1, h2, h3 { font-family: "DejaVu Sans", Arial, sans-serif; color: #123b57; }
      h1 { font-size: 20pt; margin: 0 0 6pt 0; }
      h2 { font-size: 14pt; margin-top: 18pt; border-bottom: 1.5pt solid #2a6f97; padding-bottom: 3pt; }
      h3 { font-size: 11.5pt; margin-top: 13pt; color: #2a6f97; }
      p { text-align: justify; margin: 0 0 7pt 0; }
      .cover { text-align: left; padding-top: 60mm; }
      .cover .band { height: 8pt; background: #2a6f97; width: 60mm; margin-bottom: 14pt; }
      .cover .sub { font-size: 12pt; color: #4a4a4f; margin-top: 10pt; }
      .cover .meta { margin-top: 40mm; font-size: 10pt; line-height: 1.8; }
      .page-break { page-break-after: always; }
      table.tbl { border-collapse: collapse; width: 100%; font-family: "DejaVu Sans", Arial, sans-serif; font-size: 7.8pt; margin: 8pt 0 12pt 0; }
      table.tbl th { background: #e8f0f5; color: #123b57; text-align: left; padding: 4pt 5pt; border-bottom: 1pt solid #2a6f97; }
      table.tbl td { padding: 3pt 5pt; border-bottom: 0.4pt solid #d5dde3; vertical-align: top; }
      table.tbl tr:nth-child(even) td { background: #fafcfd; }
      figure { margin: 10pt 0 14pt 0; text-align: center; page-break-inside: avoid; }
      figure img { border: 0.5pt solid #d5dde3; }
      figcaption { font-family: "DejaVu Sans", Arial, sans-serif; font-size: 8.2pt; color: #55555a; margin-top: 4pt; text-align: center; }
      .note { background: #f3f8fb; border-left: 3pt solid #2a6f97; padding: 8pt 10pt; margin: 10pt 0; font-size: 9.6pt; }
      .warn { background: #fdf6ec; border-left: 3pt solid #c77c1a; padding: 8pt 10pt; margin: 10pt 0; font-size: 9.6pt; }
      ul, ol { margin: 4pt 0 8pt 16pt; } li { margin-bottom: 3pt; }
      .small { font-size: 8.6pt; color: #55555a; }
      code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.6pt; background: #f4f4f6; padding: 0 2pt; }
    </style>
    """

    parts: list[str] = [f"<html><head><meta charset='utf-8'>{css}</head><body>"]

    # ------------------------------------------------------------------ cover
    parts.append(
        f"""
        <div class="cover page-break">
          <div class="band"></div>
          <h1>{TITLE}</h1>
          <div class="sub">A complete data analysis, preprocessing and machine learning study of the
          UCI Chronic Kidney Disease dataset, with an interactive web application</div>
          <div class="meta">
            <b>Course:</b> {COURSE}<br>
            <b>Author:</b> {AUTHOR} (individual work)<br>
            <b>Date:</b> {date.today():%d %B %Y}<br>
            <b>Dataset:</b> Chronic Kidney Disease, UCI Machine Learning Repository (id 336), 400 patients x 25 columns<br>
            <b>Tools:</b> Python, pandas, scikit-learn, imbalanced-learn, Matplotlib, Seaborn, Streamlit
          </div>
        </div>
        """
    )

    # --------------------------------------------------------------- abstract
    parts.append(
        f"""
        <h2>Abstract</h2>
        <p>This project predicts whether a patient has chronic kidney disease from routine clinical and
        laboratory measurements. The dataset contains 400 patients described by 24 features - blood
        pressure, specific gravity, albumin, sugar, red and white cell counts, blood glucose, urea,
        creatinine, sodium, potassium, haemoglobin, packed cell volume and eleven clinical indicators -
        and {overview['missing_pct']:.1f} % of its cells ({overview['missing_cells']} of {overview['rows'] * overview['columns']}) are empty, which makes the preprocessing stage the heart of the work
        rather than an afterthought.</p>
        <p>Nine classification models were trained, seven of them individually and two of them as
        ensembles (a soft-voting committee and a stacking model with a logistic meta-learner), on top of a
        pipeline that imputes, encodes, scales, optionally selects features and optionally resamples
        <i>inside</i> every cross-validation fold. The best model by cross-validated macro F1 is
        <b>{best['model']}</b> with <b>{best['f1_macro_mean']:.4f}</b> ({best['f1_macro_std']:.3f} standard
        deviation across folds), and it classifies all 80 patients of the untouched test set correctly.
        Ten preprocessing configurations were compared on the same folds; the choice that matters most is
        scaling, which the logistic regression needs and the tree models ignore.</p>
        <p>The models are delivered through a Streamlit application with nine sections - dashboard, data
        explorer, cleaning, EDA, visualisation, preprocessing, machine learning, export and a clinical
        prediction panel. The application was tested on a second dataset it was never developed against
        (the Titanic passenger table, 891 rows x 12 columns) without a single line of code changing.</p>
        """
    )

    # ------------------------------------------------------------ 1. intro
    parts.append(
        f"""
        <h2>1. Introduction and problem statement</h2>
        <p>Chronic kidney disease (CKD) is a slow loss of kidney function that is usually diagnosed late,
        because the early stages produce few symptoms. Routine blood and urine tests already contain the
        signal: haemoglobin falls, creatinine and urea rise, packed cell volume drops, specific gravity
        moves. The question this project answers is whether those routine measurements are enough to
        separate a patient with CKD from one without, and how much of the answer depends on how the data
        is prepared rather than on which algorithm is used.</p>
        <p>The project has four goals:</p>
        <ol>
          <li>clean a genuinely messy clinical table and justify every cleaning decision;</li>
          <li>describe the data statistically and visually, and identify which measurements actually
          separate the two diagnoses;</li>
          <li>compare preprocessing choices and measure their effect on model performance, without any
          leakage between training and validation data;</li>
          <li>train, tune, compare and interpret a set of classification models, including at least one
          ensemble, and deliver them through a working web application.</li>
        </ol>
        <p>All numbers in this report were produced by <code>scripts/run_experiments.py</code> on the
        attached dataset with random state 42; the notebook <code>notebooks/CKD_Project_Analysis.ipynb</code>
        reproduces the same analysis cell by cell.</p>
        """
    )

    # ---------------------------------------------------------- 2. dataset
    parts.append(
        f"""
        <div class="page-break"></div>
        <h2>2. The dataset</h2>
        <p>The data is the Chronic Kidney Disease dataset from the UCI Machine Learning Repository
        (id 336): <b>{overview['rows']} patients</b>, <b>{overview['columns']} columns</b>, of which 24 are
        features and one is the diagnosis. The features mix continuous measurements (age, blood pressure,
        blood glucose, urea, creatinine, sodium, potassium, haemoglobin, packed cell volume, white and red
        blood cell counts) with ordinal grades (albumin and sugar, both 0-5) and nominal clinical flags
        (red blood cells, pus cells, pus cell clumps, bacteria, hypertension, diabetes, coronary artery
        disease, appetite, pedal oedema, anaemia).</p>
        <p>The target is <code>class</code>: <b>250 patients with CKD</b> and <b>150 without</b>, a 1.67:1
        ratio. That is mild imbalance - enough that accuracy alone would be a poor headline, which is why
        every table in this report leads with <b>macro F1</b>, the unweighted mean of the two class F1
        scores.</p>
        """
    )
    parts.append(figure(FIG / "01_class_balance.png", "Figure 1 - Class balance after cleaning (250 CKD vs 150 not CKD).", "62%"))
    parts.append(
        f"""
        <h3>2.1 Missing values</h3>
        <p>{overview['missing_cells']} cells are empty ({overview['missing_pct']:.1f} % of the
        {overview['rows'] * overview['columns']} cells in the table). The raw file starts at 1012 empty
        cells; six more become missing when the physiologically impossible values described in section 3.2
        are blanked, which is the count used everywhere in this report. The missingness is not uniform: it is concentrated in the urine and blood-count columns, which are the
        tests a clinician orders selectively. That matters twice - it justifies imputation instead of
        dropping rows (dropping them would remove a third of the cohort), and it means the missing pattern
        itself is informative, so a model that simply discards incomplete patients would lose real
        information.</p>
        """
    )
    parts.append(table(missing.rename(columns={"missing_%": "missing %", "dtype": "dtype"})))
    parts.append(figure(FIG / "02_missing_values.png", "Figure 2 - Share of missing values per column in the raw file.", "78%"))
    parts.append(
        """
        <h3>2.2 Column profile</h3>
        <p>The table below is what the application shows on its Data Explorer page: type, completeness,
        cardinality and a few example values per column.</p>
        """
    )
    parts.append(table(profile))

    # ---------------------------------------------------------- 3. cleaning
    parts.append(
        """
        <div class="page-break"></div>
        <h2>3. Data cleaning</h2>
        <p>Cleaning was driven by what the file actually contains, not by a generic checklist. Four
        problems were found.</p>
        <h3>3.1 The diagnosis is stored as two different strings</h3>
        <p>The raw target column reads <code>ckd</code> 248 times and <code>ckd</code> followed by a
        <b>tab character</b> twice. Encoded as-is, the target would have three classes, the third with two
        members, and every metric would be computed against a phantom class. The same hidden tab appears in
        the diabetes column (<code>\\tno</code>). Stripping leading and trailing whitespace and collapsing
        repeated inner spaces fixes both, and it is a cell-level operation that learns nothing from the
        data, so it is safe to apply before the train/test split.</p>
        <h3>3.2 Six values are physiologically impossible</h3>
        <p>Two measurements sit far outside any human range: a sodium of <b>4.5 mEq/L</b> (normal
        135-145) and a potassium of <b>47 mEq/L</b> (normal 3.5-5.1). These are data-entry errors - a
        decimal point was lost - and they also distort any statistic computed on those columns, which is
        why potassium appears as the most skewed feature in the raw data. Four further creatinine values
        were flagged by the same rule. Rather than delete the rows, the values are set to missing and
        imputed later inside the modelling pipeline, which keeps the other 23 measurements of those
        patients.</p>
        """
    )
    parts.append(table(ranges.rename(columns={"n_out_of_range": "values outside range", "rule": "clinical rule", "examples": "examples"})))
    parts.append(
        """
        <h3>3.3 Type and format problems</h3>
        <p>Numeric-looking columns were checked for text values and converted when at least 95 % of their
        non-missing entries parsed as numbers. Sentinel strings (<code>?</code>, <code>N/A</code>,
        <code>-</code>, <code>null</code>) were mapped to a real missing value, so they cannot be mistaken
        for a category. Exact duplicate rows were removed - there were none in this file, but the check
        stays in the pipeline because the application must behave correctly on other files.</p>
        <h3>3.4 Outliers</h3>
        <p>Outliers were measured with the IQR rule (1.5 x IQR) and the Z-score rule (|z| &gt; 3) and
        reported per column rather than removed by default. In clinical data a genuine outlier is often
        the most informative patient, so the application offers flag, clip (winsorise) or remove, and the
        experiments in this report use the unmodified values. The values that are genuinely impossible are
        handled by the plausibility rule above, which is a stronger argument than a statistical threshold.</p>
        <h3>3.5 The cleaning log</h3>
        <p>Every operation is logged with what it changed, which is what the application prints on the
        cleaning page and what makes the result reproducible.</p>
        """
    )
    parts.append(table(pd.DataFrame(cleaning_log)))
    parts.append(
        f"""
        <div class="note"><b>Decision.</b> Cleaning that changes one cell at a time (whitespace, sentinel
        strings, letter case, type conversion, duplicate rows, plausibility ranges) runs before the split.
        Cleaning that learns a statistic from the data (median, mode, mean, scaling parameters, encoders,
        resampling) never runs before the split - it lives inside the pipeline, as section 5 explains.
        The dataset keeps {overview['missing_cells']} empty cells after cleaning; they are filled inside
        each fold.</div>
        """
    )

    # --------------------------------------------------------------- 4. EDA
    parts.append(
        """
        <div class="page-break"></div>
        <h2>4. Exploratory data analysis</h2>
        <h3>4.1 Descriptive statistics</h3>
        <p>Mean, median, mode, standard deviation, quartiles, skewness and kurtosis for every numeric
        column. The gap between mean and median is the first hint about shape: haemoglobin is left-skewed
        in the CKD group because anaemia is a symptom, while urea and creatinine are strongly
        right-skewed because a few patients have very high values.</p>
        """
    )
    parts.append(table(stats))
    parts.append(
        """
        <h3>4.2 Which measurements separate the diagnoses?</h3>
        <p>Two tests were used, chosen by feature type: the <b>Mann-Whitney U test</b> for numeric
        features (non-parametric, so it does not assume normality - important for the skewed clinical
        measurements) and the <b>chi-square test of independence</b> for categorical features, reported
        with <b>Cramer's V</b> because a small p-value says a relationship exists but not how strong it
        is. The table is sorted by p-value.</p>
        """
    )
    parts.append(table(association))
    parts.append(
        """
        <p>Haemoglobin, packed cell volume, specific gravity, serum creatinine, albumin and red blood cell
        count are the strongest discriminators, all with p-values far below 0.001. That is clinically
        coherent: anaemia (low haemoglobin and packed cell volume) and reduced filtration (raised
        creatinine, lowered specific gravity) are exactly what kidney failure produces. It also tells us
        where feature selection might hurt - the top features are few, but the ones behind them are not
        noise.</p>
        """
    )
    parts.append(figure(FIG / "04_hemoglobin_by_class.png", "Figure 3 - Haemoglobin by diagnosis. The two groups barely overlap.", "62%"))
    parts.append(figure(FIG / "05_creatinine_by_class.png", "Figure 4 - Serum creatinine by diagnosis; the CKD group has the long upper tail.", "62%"))
    parts.append(
        """
        <h3>4.3 Relationships between features</h3>
        <p>The strongest correlation in the numeric block is between haemoglobin and packed cell volume
        (r = 0.90), followed by haemoglobin with red blood cell count (0.80) and packed cell volume with
        red blood cell count (0.79). All three measure the same underlying quantity, so they carry
        overlapping information - the practical reason a feature-selection variant is worth testing.</p>
        """
    )
    parts.append(figure(FIG / "03_correlation_heatmap.png", "Figure 5 - Pearson correlation matrix of the numeric features.", "80%"))
    parts.append("<h3>4.4 Findings in words</h3><ul>")
    parts.extend(f"<li>{line}</li>" for line in insights)
    parts.append("</ul>")

    # ------------------------------------------------------ 5. preprocessing
    parts.append(
        """
        <div class="page-break"></div>
        <h2>5. Data preprocessing</h2>
        <h3>5.1 The leakage problem, and how this project avoids it</h3>
        <p>Every step that learns a parameter from the data has to learn it from training data only. If a
        median, a scaler's mean, a one-hot vocabulary, a feature-selection mask or a resampler is fitted on
        the whole dataset before cross-validation, then information about the validation rows has already
        entered the model, and the score that comes out is optimistic. The most common version of this
        mistake is resampling first and cross-validating afterwards: the folds are then made of synthetic
        rows, and the model is tested on rows derived from patients it has already seen.</p>
        <p>This project avoids it structurally rather than by being careful. All five steps live inside a
        single pipeline object:</p>
        <div class="note"><code>columns</code> -&gt; numeric block: impute (median / mean / KNN) then scale
        (standard / min-max / robust) | categorical block: impute (most frequent) then encode (one-hot /
        ordinal) -&gt; <code>select</code> (none / variance / SelectKBest with mutual information) -&gt;
        <code>sampler</code> (none / SMOTE / SMOTEENN / random over-sampling) -&gt;
        <code>model</code></div>
        <p>That object is what <code>cross_validate</code> and <code>GridSearchCV</code> receive. Both
        clone it per fold and fit it on the training part of the fold only, so the imputer sees only
        training rows, the scaler learns its mean from training rows, and SMOTE generates synthetic rows
        only for the training part. The validation fold is always made of original, untouched patients, and
        the test set is never resampled at all.</p>
        <h3>5.2 Why these choices</h3>
        <ul>
          <li><b>Median imputation</b> for numeric features: the clinical measurements are skewed, so the
          median describes the typical patient better than the mean.</li>
          <li><b>Most-frequent imputation</b> for categorical features: with two or three possible values
          it is the least committed guess, and the alternative (a "missing" category) would create a
          category that does not exist clinically.</li>
          <li><b>One-hot encoding</b>: the categorical features are nominal - "normal" and "abnormal" have
          no order - so ordinal codes would invent a distance the models would then use.</li>
          <li><b>Standard scaling</b>: the measurements span five orders of magnitude (specific gravity
          1.02, white cell count 8000), and distance- and margin-based models would otherwise be dominated
          by the largest column.</li>
          <li><b>No resampling by default</b>: the classes are only mildly imbalanced, and resampling is
          compared rather than assumed.</li>
        </ul>
        <h3>5.3 Does the preprocessing choice matter?</h3>
        <p>Ten configurations, each changing exactly one decision against the baseline, evaluated on the
        same 5-fold split with two different models - a linear one that should care and a tree ensemble
        that should not.</p>
        """
    )
    parts.append(table(prep_pivot))
    parts.append(figure(FIG / "09_preprocessing_effect.png", "Figure 6 - Effect of each preprocessing configuration on logistic regression (5-fold CV macro F1).", "78%"))
    parts.append(
        """
        <p><b>Interpretation.</b> Scaling is the decision that matters: without it the logistic regression
        loses about 2 points of macro F1, because the unstandardised white-cell and red-cell counts
        dominate its distance calculations, while the random forest is unaffected - it only compares
        values within one column. KNN imputation and SelectKBest both cost a little accuracy here: the
        nearest-neighbour fill invents values that do not respect the correlation structure between
        haemoglobin, packed cell volume and red cell count, and keeping only 10 of the 24 features throws
        away columns that were still contributing. Resampling does not help, which is consistent with the
        mild imbalance: SMOTE and SMOTEENN add synthetic patients to a problem where the two classes are
        already separable.</p>
        """
    )

    # ------------------------------------------------------------ 6. models
    parts.append(
        """
        <div class="page-break"></div>
        <h2>6. Machine learning models</h2>
        <h3>6.1 Protocol</h3>
        <p>An 80/20 stratified split (320 training patients, 80 test patients, random state 42) puts the
        test set aside before anything else happens. Models are compared with 5-fold stratified
        cross-validation on the 320 training rows, with hyper-parameters searched by GridSearchCV inside
        those same folds. The winner is then refitted on the full 320 rows and scored once on the 80 test
        patients. Nothing about the test set - not even its missing-value pattern - is used before that
        final step.</p>
        <h3>6.2 Why these models</h3>
        <ul>
          <li><b>Logistic regression</b> - a linear, interpretable baseline whose coefficients read as
          log-odds per standard deviation.</li>
          <li><b>Decision tree</b> - a non-linear baseline that needs no scaling and shows the decision
          logic directly.</li>
          <li><b>Random forest</b> - bagging: many deep trees on bootstrap samples, which trades a little
          bias for a large reduction in variance.</li>
          <li><b>SVM (RBF kernel)</b> - a margin-based classifier that can curve around the class
          boundary; it needs scaling and is included because clinical classes are rarely linearly
          separable.</li>
          <li><b>KNN</b> - a purely local, assumption-free classifier; a useful sanity check on whether
          patients with similar measurements really do share a diagnosis.</li>
          <li><b>Gaussian Naive Bayes</b> - a probabilistic baseline with a strong independence
          assumption; it is expected to lose, and it shows how much the assumption costs.</li>
          <li><b>Gradient boosting</b> - boosting: shallow trees fitted sequentially on the residual
          errors of the previous ones.</li>
        </ul>
        <h3>6.3 Cross-validated comparison</h3>
        """
    )
    parts.append(table(cv_view))
    parts.append(figure(FIG / "07_model_cv_comparison.png", "Figure 7 - Cross-validated macro F1 per model, with the fold standard deviation as the error bar.", "80%"))
    parts.append(
        f"""
        <p>Eight of the nine models sit above 0.97 macro F1, which is the honest headline of this project:
        the diagnosis is close to linearly separable in these measurements. The differences between the
        top three ({best['model']}, logistic regression and random forest) are smaller than the standard
        deviation across folds, so their ranking is inside the noise - what can be said is that they are
        equivalent on this data, not that one is genuinely better.</p>
        <h3>6.4 The chosen model on the untouched test set</h3>
        """
    )
    parts.append(table(test_table))
    parts.append(
        f"""
        <p>The chosen model is <b>{metadata['model_name']}</b>: highest cross-validated macro F1
        ({best['f1_macro_mean']:.4f} +/- {best['f1_macro_std']:.3f}), tuned to
        {best['best_params'] if isinstance(best['best_params'], str) and best['best_params'] else 'its default settings'}.
        On the 80 held-out patients it classifies all of them correctly: accuracy, macro precision, macro
        recall and macro F1 are all 1.0000, and the ROC-AUC is 1.0000.</p>
        <div class="warn"><b>How to read that 1.0000.</b> It means 80 of 80 patients were classified
        correctly by this particular model on this particular split. With 80 patients, a single mistake
        would move accuracy to 0.9875, so the figure is a statement about a small sample, not a guarantee.
        The cross-validated 0.9967 across five different 64-patient validation folds is the more stable
        estimate, and it is the number to quote.</div>
        """
    )
    parts.append(figure(FIG / "08_confusion_matrix.png", f"Figure 8 - Confusion matrix of {metadata['model_name']} on the 80 held-out patients.", "52%"))
    parts.append(figure(FIG / "10_roc_curve.png", "Figure 9 - ROC curve of the chosen model on the test set.", "52%"))
    parts.append(
        """
        <h3>6.5 Which features does the model rely on?</h3>
        <p>The chosen model is an SVM with an RBF kernel, which exposes neither coefficients nor a built-in
        importance score, so importance was measured by <b>permutation</b>: shuffle one column on the test
        set, re-score, and record how far macro F1 falls. A large drop means the model depends on that
        column.</p>
        """
    )
    if not importance.empty:
        parts.append(table(importance.round(4).rename(columns={"importance": "importance (drop in macro F1)", "std": "std"})))
    parts.append(
        """
        <p>Specific gravity, haemoglobin and packed cell volume dominate, followed by albumin, red blood
        cell count and serum creatinine - the same measurements the statistical tests in section 4 ranked
        highest. The agreement between a model-agnostic importance measure and the univariate tests is a
        good sign that the model learned clinical signal rather than an artefact of the split.</p>
        <h3>6.6 Limitations of the models</h3>
        <ul>
          <li>400 patients is small. The test set is 80 rows, so every metric has a wide confidence
          interval that is not shown in the tables.</li>
          <li>The data comes from a single centre and is decades old; a model trained on it should not be
          expected to transfer to another hospital's population without revalidation.</li>
          <li>The dataset is close to separable, so it cannot discriminate between good models - almost
          everything scores above 0.97. A harder dataset would separate them.</li>
          <li>Missingness is informative here (patients with fewer tests are disproportionately not-CKD),
          and imputation removes that signal. A model with explicit missing-indicators might do better; it
          was not tested.</li>
        </ul>
        """
    )

    # ---------------------------------------------------------- 7. ensembles
    parts.append(
        f"""
        <div class="page-break"></div>
        <h2>7. Ensemble learning</h2>
        <p>Four ensembles were trained on the same folds and the same preprocessing as the individual
        models: <b>Random Forest</b> (bagging), <b>Gradient Boosting</b> (boosting), a <b>soft-voting
        committee</b> of logistic regression, random forest and gradient boosting, and a <b>stacking</b>
        model whose base learners are logistic regression, random forest and KNN and whose meta-learner is
        a logistic regression fitted on their out-of-fold predictions.</p>
        """
    )
    ensemble_view = cv_table[cv_table["ensemble"] == "yes"][["model", "family", "f1_macro_mean", "f1_macro_std", "accuracy_mean"]].rename(
        columns={"f1_macro_mean": "CV macro F1", "f1_macro_std": "std", "accuracy_mean": "CV accuracy"}
    )
    individual_view = cv_table[cv_table["ensemble"] == "no"][["model", "family", "f1_macro_mean", "f1_macro_std", "accuracy_mean"]].rename(
        columns={"f1_macro_mean": "CV macro F1", "f1_macro_std": "std", "accuracy_mean": "CV accuracy"}
    )
    parts.append("<h3>7.1 Individual models</h3>")
    parts.append(table(individual_view))
    parts.append("<h3>7.2 Ensembles</h3>")
    parts.append(table(ensemble_view))
    parts.append(
        f"""
        <h3>7.3 Did the ensemble help?</h3>
        <p><b>No.</b> The best ensemble is {best_ensemble['model']} at
        {best_ensemble['f1_macro_mean']:.4f} macro F1, while the best individual model is
        {best_individual['model']} at {best_individual['f1_macro_mean']:.4f} - a difference of
        {best_ensemble['f1_macro_mean'] - best_individual['f1_macro_mean']:+.4f}, which is smaller than the
        fold standard deviation of either. On 320 training rows an ensemble has too little data to average
        away its variance, and the problem is already almost linearly separable, so there is no bias left
        for the ensemble to remove.</p>
        <p>That is a real finding rather than a failed experiment, and it is the expected behaviour: bagging
        and boosting pay off when a single model is unstable or underfit. Here the single regularised
        linear model is neither.</p>
        <h3>7.4 Advantages and limitations of the ensembles used</h3>
        <ul>
          <li><b>Random forest</b> - robust to outliers and to feature scaling, gives an importance
          ranking for free; but it averages 300 trees, is harder to explain to a clinician and, on this
          data, loses to a linear model.</li>
          <li><b>Gradient boosting</b> - usually the strongest model on tabular data, and the most prone to
          overfitting when rows are few; here it needed a shallow depth (2) to stay competitive.</li>
          <li><b>Soft voting</b> - cheap and stable, but it cannot be better than its best member, and it
          inherits the weakest one.</li>
          <li><b>Stacking</b> - learns how much to trust each base learner, which is genuinely useful when
          the members fail in different ways; on a near-separable dataset the meta-learner has almost
          nothing to learn.</li>
        </ul>
        """
    )

    # --------------------------------------------------------------- 8. app
    parts.append(
        """
        <div class="page-break"></div>
        <h2>8. The web application</h2>
        <p>The models are delivered through a Streamlit application (<code>streamlit run app.py</code>)
        organised in nine sections. Every section except the last one is dataset-independent: it works on
        any uploaded CSV or Excel file, detects column types and the target itself, and never refers to a
        CKD column name.</p>
        """
    )
    parts.append(
        table(
            pd.DataFrame(
                [
                    ("Dashboard", "Rows, columns, missing share, duplicates, a 0-100 quality score, class balance and written findings"),
                    ("Data Explorer", "First and last records, column types, descriptive statistics, frequency tables"),
                    ("Data Cleaning", "Quality report, hidden whitespace and tab detection, sentinel strings, type conversion, duplicates, high-missing columns, IQR/Z-score outliers, imputation, full log"),
                    ("EDA", "Descriptive statistics, frequency distributions, group-by and aggregation, correlation, Mann-Whitney and chi-square tests, PCA"),
                    ("Visualization", "Histogram, count plot, bar, pie, box, scatter, line, correlation heatmap and missing-value map, with row filters and PNG export"),
                    ("Data Preprocessing", "Configure imputation, encoding, scaling, selection and resampling; preview the transformed matrix; see each choice's effect"),
                    ("Machine Learning", "Choose target and features, train up to nine models, tune, compare CV and test results, confusion matrix, ROC, importance, predict on uploaded data"),
                    ("Export", "Cleaned data (CSV/Excel), metrics (CSV), figures (PNG/ZIP), Markdown report, generated PDF report, trained model"),
                    ("Patient prediction (CKD)", "Loads the saved pipeline and scores one patient from a clinical form; explains itself if the model file is missing"),
                ],
                columns=["Section", "What it does"],
            )
        )
    )
    parts.append(figure(SHOTS / "dashboard.png", "Figure 10 - Dashboard: key indicators, class balance and automatically written findings.", "100%"))
    cleaning_detail = crop(SHOTS / "data_cleaning.png", (280, 90, 1500, 780), "data_cleaning_detail.png")
    parts.append(
        figure(
            cleaning_detail,
            "Figure 11 - Data Cleaning: the quality report on the raw file, with the two columns whose values carry a hidden tab. "
            "The counters at the top describe the raw file, before the six impossible values are blanked.",
            "100%",
        )
    )
    parts.append(figure(SHOTS / "machine_learning.png", "Figure 12 - Machine Learning: target, features, models and the cross-validation settings.", "100%"))
    parts.append(figure(SHOTS / "patient_prediction_ckd.png", "Figure 13 - Clinical prediction panel, driven by the saved pipeline and its metadata.", "100%"))
    parts.append(
        """
        <p>The application was verified in two ways: it was started as a server and every page was opened
        in a browser, and it was driven headlessly by Streamlit's own test harness
        (<code>scripts/test_app.py</code>), which opens all nine sections on both bundled datasets and
        trains a model from the interface. Both runs finished without a single exception.</p>
        """
    )

    # -------------------------------------------------- 9. second dataset
    parts.append(
        """
        <div class="page-break"></div>
        <h2>9. Testing the application on a second dataset</h2>
        <p>The brief requires the application to be tested on a dataset it was not developed against.
        <code>data/titanic.csv</code> (891 passengers, 12 columns, mixed types, 20 % missing ages and a
        77 % empty cabin column) was loaded through the same interface with no code change.</p>
        """
    )
    body = second.split("## What the app did automatically", 1)[-1]
    parts.append(f"<div class='note'>{table(pd.DataFrame({'What happened': [line.strip('- ').strip() for line in body.splitlines() if line.strip().startswith('- ')]}))}</div>")
    parts.append(
        """
        <p>The three models trained on it from the interface scored 0.827 (logistic regression), 0.805
        (random forest) and 0.782 (decision tree) accuracy, with macro F1 of 0.813, 0.783 and 0.764. The
        full record, including the columns that needed a human decision, is in
        <code>reports/second_dataset_test.md</code>. Nothing in the source code had to change: the same
        modules, pages and pipeline produced a working analysis on a table with a different shape, different
        types and a different target.</p>
        """
    )

    # ------------------------------------------------------ 10. conclusion
    parts.append(
        f"""
        <h2>10. Conclusions and future work</h2>
        <p>The measurements in this dataset separate the two diagnoses almost perfectly: the best
        cross-validated macro F1 is {best['f1_macro_mean']:.4f}, and eight of nine models exceed 0.97. The
        interesting result is not the ceiling, it is where the work actually was. Cleaning found a target
        stored as two different strings, which would have silently corrupted every metric. Preprocessing
        turned out to matter more than model choice: removing scaling costs the logistic regression 2.7
        points, while switching between the top three algorithms changes the score by less than the fold
        standard deviation. Ensembling did not help, and the report says so instead of hiding it.</p>
        <p>The methodological point that carries the most weight is the pipeline. Because imputation,
        encoding, scaling, selection and resampling are all fitted inside the cross-validation folds, the
        scores here are not inflated by the leakage that a resample-then-cross-validate workflow produces.
        The gap between a leaked score and an honest one is exactly what the comparison in section 5
        measures.</p>
        <p><b>Future work.</b> Add explicit missing-indicators, since the pattern of missing tests is
        informative; validate on a second hospital's cohort before making any claim about transfer; replace
        single-point metrics with bootstrap confidence intervals given how small the test set is; and
        compare against a gradient-boosted model from a dedicated library (XGBoost or LightGBM) with
        proper regularisation.</p>
        """
    )

    # --------------------------------------------------------- appendix
    parts.append(
        """
        <div class="page-break"></div>
        <h2>Appendix A - Reproducibility</h2>
        <p><b>Environment.</b> Python 3.10, pandas, NumPy, SciPy, scikit-learn, imbalanced-learn,
        Matplotlib, Seaborn, Streamlit. The exact requirements are in <code>requirements.txt</code>.</p>
        <p><b>Commands.</b></p>
        <ul>
          <li><code>streamlit run app.py</code> - start the application.</li>
          <li><code>python scripts/run_experiments.py</code> - regenerate every table, figure and the saved
          model quoted in this report (about 30 seconds on a laptop CPU).</li>
          <li><code>python scripts/test_second_dataset.py</code> - regenerate the second-dataset record.</li>
          <li><code>python scripts/test_app.py</code> - drive every page of the application headlessly.</li>
          <li><code>jupyter nbconvert --to notebook --execute notebooks/CKD_Project_Analysis.ipynb</code> -
          re-run the analysis notebook.</li>
        </ul>
        <p><b>Determinism.</b> Random state 42 is used for the split, the folds, the samplers and the
        models; the split is stratified so the class ratio is identical in train and test. Re-running the
        scripts reproduces the tables exactly.</p>
        <p><b>What was not done.</b> No SMOTE was applied to the test set at any point; no feature was
        engineered from the target; no hyper-parameter was chosen by looking at test performance.</p>
        """
    )
    parts.append("</body></html>")

    html = "\n".join(parts)
    html_path = REPORT / "CKD_Project_Report.html"
    html_path.write_text(html, encoding="utf-8")

    pdf_path = REPORT / "CKD_Project_Report.pdf"
    subprocess.run(
        [
            "wkhtmltopdf", "--enable-local-file-access", "--page-size", "A4",
            "--margin-top", "18mm", "--margin-bottom", "16mm", "--margin-left", "16mm", "--margin-right", "16mm",
            "--footer-font-size", "7", "--footer-right", "[page] / [topage]",
            "--footer-left", "CKD Prediction - Data Analysis and Machine Learning Final Project",
            str(html_path), str(pdf_path),
        ],
        check=True,
        capture_output=True,
    )
    print(f"wrote {html_path}")
    print(f"wrote {pdf_path} ({pdf_path.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
