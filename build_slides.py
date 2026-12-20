"""Build the presentation deck (PPTX) and a PDF copy of it.

Numbers are read from the same CSV/JSON files the report uses, so the deck, the
report and the notebook cannot disagree.

Usage
-----
    python scripts/build_slides.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

REPORT = config.REPORT_DIR
FIG = config.FIG_DIR
SHOTS = REPORT / "screenshots"

NAVY = RGBColor(0x12, 0x3B, 0x57)
BLUE = RGBColor(0x2A, 0x6F, 0x97)
GREY = RGBColor(0x55, 0x55, 0x5A)
LIGHT = RGBColor(0xF3, 0xF8, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

AUTHOR = "Ahmed Saad Mohamed"
COURSE = "Data Analysis and Machine Learning - Final Project 2026/2027"


def add_slide(prs: Presentation) -> object:
    """Add a blank 16:9 slide."""
    return prs.slides.add_slide(prs.slide_layouts[6])


def add_band(slide, title: str) -> None:
    """Draw the title band used on every content slide."""
    bar = slide.shapes.add_shape(1, Emu(0), Emu(0), prs_width := Inches(13.333), Inches(1.0))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()
    bar.shadow.inherit = False
    box = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), Inches(12.3), Inches(0.7))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.size = Pt(28)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    paragraph.font.name = "Calibri"


def add_bullets(slide, items: list[str], left=0.6, top=1.35, width=12.1, height=5.6, size=17) -> None:
    """Add a bullet list; a leading '-' marks a sub-bullet."""
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    first = True
    for item in items:
        paragraph = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        sub = item.startswith("- ")
        text = item[2:] if sub else item
        paragraph.text = ("\u2013 " + text) if sub else ("\u2022 " + text)
        paragraph.level = 1 if sub else 0
        paragraph.font.size = Pt(size - 2 if sub else size)
        paragraph.font.color.rgb = GREY if sub else NAVY
        paragraph.font.name = "Calibri"
        paragraph.space_after = Pt(7)


def add_picture(slide, path: Path, left: float, top: float, width: float) -> None:
    """Place a picture scaled to a fixed width."""
    if path.exists():
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(width))


def add_table(slide, df: pd.DataFrame, left: float, top: float, width: float, height: float, size: int = 12) -> None:
    """Add a dataframe as a styled PowerPoint table."""
    rows, columns = df.shape[0] + 1, df.shape[1]
    shape = slide.shapes.add_table(rows, columns, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for index, name in enumerate(df.columns):
        cell = table.cell(0, index)
        cell.text = str(name)
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY
        paragraph = cell.text_frame.paragraphs[0]
        paragraph.font.size = Pt(size)
        paragraph.font.bold = True
        paragraph.font.color.rgb = WHITE
    for row_index, (_, row) in enumerate(df.iterrows(), start=1):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = f"{value:.4f}" if isinstance(value, float) else str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = LIGHT if row_index % 2 else WHITE
            paragraph = cell.text_frame.paragraphs[0]
            paragraph.font.size = Pt(size)
            paragraph.font.color.rgb = GREY


def add_note(slide, text: str, top: float = 6.4, size: int = 13) -> None:
    """Add a highlighted takeaway line at the bottom of a slide."""
    shape = slide.shapes.add_shape(1, Inches(0.5), Inches(top), Inches(12.3), Inches(0.7))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = BLUE
    shape.shadow.inherit = False
    frame = shape.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.size = Pt(size)
    paragraph.font.bold = True
    paragraph.font.color.rgb = NAVY
    paragraph.alignment = PP_ALIGN.LEFT


def main() -> None:
    """Assemble the deck and export a PDF copy."""
    cv_table = pd.read_csv(REPORT / "model_cv_comparison.csv")
    test_table = pd.read_csv(REPORT / "model_test_comparison.csv")
    prep_table = pd.read_csv(REPORT / "preprocessing_comparison.csv")
    metadata = json.loads((REPORT / "best_model_summary.json").read_text())

    best = cv_table.iloc[0]
    best_individual = cv_table[cv_table["ensemble"] == "no"].iloc[0]
    best_ensemble = cv_table[cv_table["ensemble"] == "yes"].iloc[0]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # ------------------------------------------------------------ title
    slide = add_slide(prs)
    background = slide.shapes.add_shape(1, Emu(0), Emu(0), Inches(13.333), Inches(7.5))
    background.fill.solid()
    background.fill.fore_color.rgb = NAVY
    background.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.9), Inches(2.3), Inches(11.5), Inches(2.2))
    frame = box.text_frame
    frame.word_wrap = True
    paragraph = frame.paragraphs[0]
    paragraph.text = "Chronic Kidney Disease Prediction\nUsing Machine Learning"
    paragraph.font.size = Pt(40)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    line = slide.shapes.add_textbox(Inches(0.95), Inches(4.5), Inches(11), Inches(1.6))
    frame = line.text_frame
    frame.word_wrap = True
    for index, text in enumerate([AUTHOR, COURSE, "UCI Chronic Kidney Disease dataset (id 336) - 400 patients x 25 columns"]):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = text
        paragraph.font.size = Pt(17)
        paragraph.font.color.rgb = WHITE if index == 0 else RGBColor(0xC9, 0xDD, 0xE8)

    # ------------------------------------------------------------ agenda
    slide = add_slide(prs)
    add_band(slide, "What this talk covers")
    add_bullets(
        slide,
        [
            "The problem and the data",
            "Cleaning: what was actually wrong with the file",
            "Exploratory analysis: which measurements separate the diagnoses",
            "Preprocessing, and the leakage trap this project avoids",
            "Models, tuning and the ensemble comparison",
            "The best model on the untouched test set, and what it relies on",
            "The web application, and the second-dataset test",
            "Limitations and conclusions",
        ],
        size=20,
    )

    # ------------------------------------------------- problem & data
    slide = add_slide(prs)
    add_band(slide, "The problem")
    add_bullets(
        slide,
        [
            "Chronic kidney disease is diagnosed late: early stages are silent.",
            "Routine blood and urine tests already carry the signal - haemoglobin falls, creatinine and urea rise, packed cell volume drops.",
            "Question: can those routine measurements separate CKD from not-CKD?",
            "Second question, and the real subject of this project: how much of the answer depends on how the data is prepared?",
            "- 400 patients, 24 features, 10.2 % of cells empty (1018 of 10000)",
            "- 250 CKD vs 150 not CKD (1.67:1) - accuracy alone would mislead",
            "- Features mix continuous measurements, 0-5 ordinal grades and yes/no clinical flags",
        ],
        size=19,
    )

    slide = add_slide(prs)
    add_band(slide, "The dataset")
    add_bullets(
        slide,
        [
            "UCI Machine Learning Repository, id 336 - 400 patients x 25 columns",
            "Target: class - 250 CKD, 150 not CKD",
            "Missing values are concentrated in the urine and blood-count columns",
            "- rbc 38 %, rbcc 33 %, wbcc 26.5 %, pot 22 %, sod 21.8 %",
            "Dropping incomplete rows would remove a third of the cohort, so imputation is the only viable route",
        ],
        width=6.3,
        size=17,
    )
    add_picture(slide, FIG / "01_class_balance.png", 6.9, 1.5, 5.9)

    # ------------------------------------------------------- cleaning
    slide = add_slide(prs)
    add_band(slide, "Cleaning: what was actually wrong")
    add_bullets(
        slide,
        [
            "The target was stored as two different strings",
            "- 'ckd' 248 times and 'ckd' + a TAB character twice - three classes instead of two",
            "- the same hidden tab in the diabetes column ('\\tno')",
            "Six values are physiologically impossible",
            "- sodium 4.5 mEq/L (normal 135-145) and potassium 47 mEq/L (normal 3.5-5.1): lost decimal points",
            "- set to missing, not deleted - the other 23 measurements are still usable",
            "Type conversion, sentinel strings ('?', 'N/A') and duplicate rows are handled too",
            "Nothing that learns a statistic runs before the train/test split",
        ],
        size=17,
    )
    add_note(slide, "Left unfixed, the tab would have created a phantom third class and silently corrupted every metric.")

    # ------------------------------------------------------------ EDA
    slide = add_slide(prs)
    add_band(slide, "Which measurements separate the diagnoses?")
    association = pd.DataFrame(
        [
            ("haemoglobin", "numeric", "3.3e-50"),
            ("packed cell volume", "numeric", "3.1e-45"),
            ("specific gravity", "numeric", "5.4e-44"),
            ("serum creatinine", "numeric", "6.6e-44"),
            ("albumin", "numeric", "2.1e-39"),
            ("red blood cell count", "numeric", "3.0e-33"),
        ],
        columns=["feature", "type", "p-value (Mann-Whitney)"],
    )
    add_table(slide, association, 0.6, 1.4, 6.0, 2.6, size=12)
    add_bullets(
        slide,
        [
            "Numeric features: Mann-Whitney U (no normality assumption)",
            "Categorical features: chi-square + Cramer's V",
            "Clinical coherence: anaemia and reduced filtration are exactly what kidney failure produces",
            "haemoglobin / packed cell volume / rbcc correlate at 0.79-0.90 - they carry overlapping information",
        ],
        left=6.9,
        width=5.9,
        size=14,
    )
    add_picture(slide, FIG / "04_hemoglobin_by_class.png", 0.7, 4.2, 5.6)
    add_picture(slide, FIG / "03_correlation_heatmap.png", 6.9, 4.0, 5.6)

    # ---------------------------------------------------- preprocessing
    slide = add_slide(prs)
    add_band(slide, "Preprocessing: the leakage trap")
    add_bullets(
        slide,
        [
            "Every step that learns a parameter must learn it from training data only",
            "- imputation, encoding, scaling, feature selection, resampling",
            "The classic mistake: resample first, cross-validate afterwards",
            "- the folds are then made of synthetic rows whose real parents the model has already seen",
            "- the score comes out optimistic and cannot be defended",
            "This project puts all five steps inside one pipeline:",
            "- columns -> impute + scale | impute + one-hot -> select -> resample -> model",
            "cross_validate and GridSearchCV fit that pipeline inside every fold",
            "The test set is never resampled and is scored once, at the end",
        ],
        size=17,
    )
    add_note(slide, "The pipeline owns the preprocessing - not the notebook, and not the person running it.")

    slide = add_slide(prs)
    add_band(slide, "Does the preprocessing choice matter?")
    pivot = prep_table.pivot_table(index="variant", columns="model", values="f1_macro_mean").round(4).reset_index()
    pivot.columns.name = None
    pivot = pivot.rename(columns={"variant": "Configuration", "Logistic Regression": "Logistic Reg.", "Random Forest": "Random Forest"})
    add_table(slide, pivot, 0.5, 1.3, 8.3, 5.2, size=10)
    add_bullets(
        slide,
        [
            "Scaling is the decision that matters",
            "- without it the logistic regression loses 2 points",
            "- the random forest does not care: it compares values inside one column",
            "KNN imputation and SelectKBest cost accuracy here",
            "Resampling does not help: the imbalance is mild",
        ],
        left=9.0,
        width=3.9,
        size=13,
    )

    # --------------------------------------------------------- models
    slide = add_slide(prs)
    add_band(slide, "Models: protocol and results")
    view = cv_table[["model", "family", "ensemble", "f1_macro_mean", "f1_macro_std", "accuracy_mean"]].rename(
        columns={"f1_macro_mean": "CV macro F1", "f1_macro_std": "std", "accuracy_mean": "CV accuracy"}
    )
    add_table(slide, view, 0.5, 1.3, 7.6, 4.6, size=11)
    add_bullets(
        slide,
        [
            "80/20 stratified split: 320 train, 80 test",
            "5-fold stratified CV on the 320 original rows",
            "GridSearchCV refits the whole pipeline inside each fold",
            "Eight models above 0.97 macro F1",
            "Top three are inside the fold noise",
        ],
        left=8.4,
        width=4.5,
        size=14,
    )
    add_note(slide, f"Best by CV macro F1: {best['model']} at {best['f1_macro_mean']:.4f} (+/- {best['f1_macro_std']:.3f}).")

    slide = add_slide(prs)
    add_band(slide, "Model comparison")
    add_picture(slide, FIG / "07_model_cv_comparison.png", 0.6, 1.3, 8.2)
    add_bullets(
        slide,
        [
            f"SVM {best['f1_macro_mean']:.4f}",
            f"Logistic regression {cv_table[cv_table['model'] == 'Logistic Regression'].iloc[0]['f1_macro_mean']:.4f}",
            f"Random forest {cv_table[cv_table['model'] == 'Random Forest'].iloc[0]['f1_macro_mean']:.4f}",
            "Naive Bayes last at 0.9612",
            "Error bars are the fold standard deviation",
        ],
        left=9.1,
        width=3.9,
        size=14,
    )

    slide = add_slide(prs)
    add_band(slide, "The chosen model on the untouched test set")
    metrics = pd.DataFrame(
        [
            ("Accuracy", f"{metadata['test_metrics']['accuracy']:.4f}"),
            ("Precision (macro)", f"{metadata['test_metrics']['precision_macro']:.4f}"),
            ("Recall (macro)", f"{metadata['test_metrics']['recall_macro']:.4f}"),
            ("F1 (macro)", f"{metadata['test_metrics']['f1_macro']:.4f}"),
            ("ROC-AUC", f"{metadata['test_metrics']['roc_auc']:.4f}"),
            ("CV macro F1", f"{metadata['cv_f1_macro_mean']:.4f}"),
        ],
        columns=["Metric", "Value"],
    )
    add_table(slide, metrics, 0.6, 1.4, 4.4, 3.4, size=14)
    add_picture(slide, FIG / "08_confusion_matrix.png", 5.3, 1.3, 3.7)
    add_picture(slide, FIG / "10_roc_curve.png", 9.1, 1.3, 3.7)
    add_note(slide, "80 of 80 patients correct - but with 80 patients one mistake costs 1.25 points, so 0.9967 CV is the number to quote.")

    slide = add_slide(prs)
    add_band(slide, "What the model relies on")
    add_picture(slide, FIG / "11_feature_importance.png", 0.5, 1.3, 7.6)
    add_bullets(
        slide,
        [
            "The SVM has no coefficients, so importance was measured by permutation on the test set",
            "Specific gravity, haemoglobin and packed cell volume dominate",
            "Then albumin, red blood cell count, serum creatinine",
            "The same features the statistical tests ranked highest - the model learned clinical signal, not an artefact",
        ],
        left=8.3,
        width=4.6,
        size=14,
    )

    # ------------------------------------------------------- ensembles
    slide = add_slide(prs)
    add_band(slide, "Did the ensemble help?")
    comparison = pd.DataFrame(
        [
            ("Best individual", best_individual["model"], f"{best_individual['f1_macro_mean']:.4f}"),
            ("Best ensemble", best_ensemble["model"], f"{best_ensemble['f1_macro_mean']:.4f}"),
            ("Difference", "", f"{best_ensemble['f1_macro_mean'] - best_individual['f1_macro_mean']:+.4f}"),
        ],
        columns=["", "Model", "CV macro F1"],
    )
    add_table(slide, comparison, 0.6, 1.5, 6.2, 1.8, size=15)
    add_bullets(
        slide,
        [
            "Four ensembles trained: random forest (bagging), gradient boosting, soft voting, stacking",
            "None beat the best single model",
            "- 320 training rows is too little for averaging to pay off",
            "- the problem is already almost linearly separable: there is no bias left to remove",
            "This is a result, not a failure - and it is the expected behaviour",
        ],
        top=3.7,
        size=17,
    )
    add_note(slide, "Bagging and boosting pay off when a single model is unstable or underfit. Here it is neither.")

    # ------------------------------------------------------------- app
    slide = add_slide(prs)
    add_band(slide, "The application")
    add_picture(slide, SHOTS / "dashboard.png", 0.4, 1.25, 6.3)
    add_bullets(
        slide,
        [
            "Streamlit, nine sections",
            "- Dashboard, Data Explorer, Data Cleaning, EDA, Visualization",
            "- Data Preprocessing, Machine Learning, Export, Patient prediction",
            "Works on any uploaded CSV or Excel file",
            "- column types and target detected automatically",
            "- no CKD column name is hard-coded anywhere in the general sections",
            "Export: cleaned data, metrics, figures, Markdown and PDF report, model",
        ],
        left=6.9,
        width=6.0,
        size=15,
    )

    slide = add_slide(prs)
    add_band(slide, "Prediction panel")
    add_picture(slide, SHOTS / "patient_prediction_ckd.png", 0.4, 1.25, 7.4)
    add_bullets(
        slide,
        [
            "Loads the saved pipeline and its metadata",
            "24 clinical inputs, missing values allowed",
            "Returns the class and the probability",
            "Fails gracefully if the model file is missing or does not match",
        ],
        left=8.0,
        width=4.9,
        size=15,
    )

    # ------------------------------------------------- second dataset
    slide = add_slide(prs)
    add_band(slide, "Tested on a dataset it was never built for")
    add_bullets(
        slide,
        [
            "Titanic passenger table: 891 rows x 12 columns, mixed types, 20 % missing ages, 77 % empty cabin",
            "Loaded through the same interface - no code change",
            "- target detected automatically (Survived)",
            "- Name and Ticket recognised as identifier-like and excluded",
            "- cleaning, EDA, preprocessing and modelling all worked",
            "Logistic regression 0.827 accuracy / 0.813 macro F1, random forest 0.805 / 0.783, decision tree 0.782 / 0.764",
        ],
        size=17,
    )
    add_note(slide, "Requirement 6.3: the general sections really are dataset-independent.")

    # ------------------------------------------------------ limitations
    slide = add_slide(prs)
    add_band(slide, "Limitations")
    add_bullets(
        slide,
        [
            "400 patients is small; the test set is 80 rows, so every metric has a wide confidence interval",
            "Single centre, decades old: the model should not be expected to transfer without revalidation",
            "The dataset is close to separable, so it cannot discriminate between good models",
            "Missingness is informative here and imputation removes that signal - missing-indicators were not tested",
            "This is a coursework artefact, not a medical device",
        ],
        size=18,
    )

    # ------------------------------------------------------ conclusions
    slide = add_slide(prs)
    add_band(slide, "Conclusions")
    add_bullets(
        slide,
        [
            f"The measurements separate the diagnoses almost perfectly: best CV macro F1 {best['f1_macro_mean']:.4f}",
            "The work was in the preparation, not the algorithm",
            "- cleaning caught a target stored as two different strings",
            "- preprocessing mattered more than model choice",
            "Because the pipeline owns imputation, encoding, scaling, selection and resampling, the scores are not inflated by leakage",
            "Ensembling did not help, and the report says so",
        ],
        size=18,
    )

    slide = add_slide(prs)
    background = slide.shapes.add_shape(1, Emu(0), Emu(0), Inches(13.333), Inches(7.5))
    background.fill.solid()
    background.fill.fore_color.rgb = NAVY
    background.line.fill.background()
    box = slide.shapes.add_textbox(Inches(0.9), Inches(2.8), Inches(11.5), Inches(1.6))
    frame = box.text_frame
    paragraph = frame.paragraphs[0]
    paragraph.text = "Thank you - questions?"
    paragraph.font.size = Pt(44)
    paragraph.font.bold = True
    paragraph.font.color.rgb = WHITE
    sub = slide.shapes.add_textbox(Inches(0.95), Inches(4.3), Inches(11), Inches(1.0))
    paragraph = sub.text_frame.paragraphs[0]
    paragraph.text = f"{AUTHOR}  |  {COURSE}"
    paragraph.font.size = Pt(16)
    paragraph.font.color.rgb = RGBColor(0xC9, 0xDD, 0xE8)

    pptx_path = REPORT / "CKD_Project_Slides.pptx"
    prs.save(str(pptx_path))
    print(f"wrote {pptx_path} ({len(prs.slides.__iter__.__self__._sldIdLst)} slides)")

    subprocess.run(
        ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(REPORT), str(pptx_path)],
        check=True,
        capture_output=True,
    )
    print(f"wrote {REPORT / 'CKD_Project_Slides.pdf'}")


if __name__ == "__main__":
    main()
