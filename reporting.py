"""Export helpers: data files, metric tables, and a generated analysis report.

The PDF is built with Matplotlib's :class:`PdfPages`, so generating a report adds
no dependency beyond the plotting library the project already uses.
"""
from __future__ import annotations

import io
import textwrap
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


# --------------------------------------------------------------------------- #
# Data files
# --------------------------------------------------------------------------- #
def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """CSV download payload."""
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "data") -> bytes:
    """Excel download payload (needs openpyxl, listed in requirements.txt)."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return buffer.getvalue()


def zip_bytes(files: dict[str, bytes]) -> bytes:
    """Bundle several in-memory files into one zip archive."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in files.items():
            archive.writestr(name, payload)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Markdown report
# --------------------------------------------------------------------------- #
def build_markdown_report(context: dict[str, Any]) -> str:
    """Assemble a readable Markdown summary of everything done in the app.

    ``context`` keys used here: dataset, overview, cleaning_log, insights,
    cv_table, test_table, best_model, best_metrics, preprocessing.
    """
    overview = context.get("overview", {})
    lines = [
        f"# Analysis report - {context.get('dataset', 'dataset')}",
        "",
        f"Generated on {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## 1. Dataset",
        "",
        f"- Rows: **{overview.get('rows', 'n/a')}**",
        f"- Columns: **{overview.get('columns', 'n/a')}**",
        f"- Missing cells: **{overview.get('missing_cells', 'n/a')}** ({overview.get('missing_pct', 0):.1f} %)",
        f"- Duplicate rows: **{overview.get('duplicate_rows', 'n/a')}**",
        f"- Numeric columns: {overview.get('numeric_columns', 'n/a')}, categorical columns: {overview.get('categorical_columns', 'n/a')}",
        "",
    ]

    cleaning_log = context.get("cleaning_log") or []
    if cleaning_log:
        lines += ["## 2. Cleaning steps", "", "| Step | What was done | Affected |", "|---|---|---|"]
        for entry in cleaning_log:
            lines.append(f"| {entry['step']} | {entry['detail']} | {entry['affected']} |")
        lines.append("")

    insights = context.get("insights") or []
    if insights:
        lines += ["## 3. Key findings", ""]
        lines += [f"- {item}" for item in insights]
        lines.append("")

    prep = context.get("preprocessing")
    if prep:
        lines += ["## 4. Preprocessing used for modelling", "", "| Step | Choice |", "|---|---|"]
        for key, value in prep.items():
            lines.append(f"| {key.replace('_', ' ').title()} | {value} |")
        lines.append("")
        lines.append("All of these steps are fitted inside the cross-validation folds, never on the full dataset.")
        lines.append("")

    cv_table = context.get("cv_table")
    if isinstance(cv_table, pd.DataFrame) and not cv_table.empty:
        lines += ["## 5. Cross-validation results", "", cv_table.to_markdown(index=False), ""]

    test_table = context.get("test_table")
    if isinstance(test_table, pd.DataFrame) and not test_table.empty:
        lines += ["## 6. Test-set results", "", test_table.to_markdown(index=False), ""]

    metrics = context.get("best_metrics") or {}
    if metrics:
        lines += [
            f"## 7. Best model - {context.get('best_model', '')}",
            "",
            "| Metric | Value |",
            "|---|---|",
        ]
        for key, value in metrics.items():
            lines.append(f"| {key} | {value:.4f} |" if isinstance(value, float) else f"| {key} | {value} |")
        lines.append("")

    lines += [
        "## 8. Reproducibility",
        "",
        "Random state 42, stratified 80/20 train-test split, 5-fold stratified cross-validation.",
        "The test set is never resampled and is scored once, after the model is chosen.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# PDF report
# --------------------------------------------------------------------------- #
def _text_page(pdf: PdfPages, title: str, body: list[str]) -> None:
    """Write one A4 text page: a heading plus wrapped lines."""
    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.07, 0.94, title, fontsize=15, fontweight="bold", va="top")
    y = 0.89
    for paragraph in body:
        for line in textwrap.wrap(str(paragraph), width=105) or [""]:
            if y < 0.07:
                break
            fig.text(0.07, y, line, fontsize=9.5, va="top", family="DejaVu Sans")
            y -= 0.022
        y -= 0.012
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _table_page(pdf: PdfPages, title: str, df: pd.DataFrame, max_rows: int = 18) -> None:
    """Write one page holding a dataframe rendered as a table."""
    frame = df.head(max_rows).copy()
    for column in frame.columns:
        if frame[column].dtype == object:
            frame[column] = frame[column].astype(str).str.slice(0, 40)
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    table = ax.table(cellText=frame.round(4).values, colLabels=list(frame.columns), loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.4)
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def _figure_page(pdf: PdfPages, title: str, png_bytes: bytes) -> None:
    """Write one page holding a saved chart."""
    import matplotlib.image as mpimg

    image = mpimg.imread(io.BytesIO(png_bytes))
    fig, ax = plt.subplots(figsize=(9, 6.5))
    ax.imshow(image)
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold")
    pdf.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def build_pdf_report(context: dict[str, Any], path: str | Path) -> Path:
    """Generate the multi-page PDF report and return its path.

    Sections: cover, dataset overview, cleaning log, findings, preprocessing,
    cross-validation table, test table, best-model metrics, then every figure that
    was passed in ``context['figures']`` as ``[(title, png_bytes), ...]``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    overview = context.get("overview", {})

    with PdfPages(path) as pdf:
        cover = [
            f"Dataset: {context.get('dataset', 'n/a')}",
            f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
            "",
            "Sections: dataset overview, data quality and cleaning, exploratory analysis, "
            "preprocessing, machine learning models and ensemble comparison, conclusions.",
        ]
        _text_page(pdf, "Data Analysis Report", cover)

        _text_page(
            pdf,
            "1. Dataset overview",
            [
                f"Rows: {overview.get('rows')}   Columns: {overview.get('columns')}",
                f"Numeric columns: {overview.get('numeric_columns')}   Categorical columns: {overview.get('categorical_columns')}",
                f"Missing cells: {overview.get('missing_cells')} ({overview.get('missing_pct', 0):.1f} %)",
                f"Duplicate rows: {overview.get('duplicate_rows')}",
            ],
        )

        cleaning_log = context.get("cleaning_log") or []
        if cleaning_log:
            _text_page(
                pdf,
                "2. Cleaning",
                [f"{entry['step']}: {entry['detail']} -> {entry['affected']}" for entry in cleaning_log],
            )

        insights = context.get("insights") or []
        if insights:
            _text_page(pdf, "3. Key findings", insights)

        prep = context.get("preprocessing") or {}
        if prep:
            _text_page(
                pdf,
                "4. Preprocessing",
                [f"{key.replace('_', ' ').title()}: {value}" for key, value in prep.items()]
                + ["", "Every step is fitted inside the cross-validation folds."],
            )

        if isinstance(context.get("cv_table"), pd.DataFrame):
            _table_page(pdf, "5. Cross-validation results", context["cv_table"])
        if isinstance(context.get("test_table"), pd.DataFrame):
            _table_page(pdf, "6. Test-set results", context["test_table"])

        metrics = context.get("best_metrics") or {}
        if metrics:
            frame = pd.DataFrame({"metric": list(metrics), "value": [round(v, 4) if isinstance(v, float) else v for v in metrics.values()]})
            _table_page(pdf, f"7. Best model - {context.get('best_model', '')}", frame)

        for title, png in context.get("figures", []):
            try:
                _figure_page(pdf, title, png)
            except Exception:  # a figure that cannot be re-read should not kill the report
                continue

        _text_page(
            pdf,
            "8. Reproducibility",
            [
                "Random state 42; stratified 80/20 train/test split; 5-fold stratified cross-validation.",
                "All learned preprocessing (imputation, encoding, scaling, feature selection, resampling) is fitted inside the folds.",
                "The test set is never resampled and is scored once, after model selection.",
            ],
        )
    return path
