"""Chart builders used by the notebook and the Streamlit app.

Every function returns a Matplotlib figure, which keeps the app free to decide
where to draw it and lets the export page save the same chart as PNG.  The
functions take column names as arguments, so they work with any dataframe.
"""
from __future__ import annotations

import io
import sys
from typing import Iterable

import matplotlib

# Inside a Jupyter kernel we keep the interactive/inline backend so charts appear in
# the notebook.  Everywhere else (Streamlit server, scripts, tests) we force Agg,
# which needs no display and is safe in headless environments.
if "IPython" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

PALETTE = "crest"
sns.set_theme(style="whitegrid", context="notebook")


def _finish(fig: plt.Figure, title: str | None = None) -> plt.Figure:
    """Apply a title and a tight layout, and return the figure."""
    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Univariate
# --------------------------------------------------------------------------- #
def histogram(df: pd.DataFrame, column: str, bins: int = 30, hue: str | None = None) -> plt.Figure:
    """Distribution of a numeric column, optionally split by a grouping column."""
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(data=df, x=column, bins=bins, hue=hue, kde=True, ax=ax, palette=PALETTE if hue else None)
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    return _finish(fig, f"Distribution of {column}" + (f" by {hue}" if hue else ""))


def count_plot(df: pd.DataFrame, column: str, hue: str | None = None, top_n: int = 15) -> plt.Figure:
    """Bar chart of value counts for a categorical column."""
    fig, ax = plt.subplots(figsize=(7, 4))
    data = df.copy()
    if data[column].nunique() > top_n:
        keep = data[column].value_counts().head(top_n).index
        data[column] = np.where(data[column].isin(keep), data[column], "other")
    sns.countplot(data=data, y=column, hue=hue, ax=ax, palette=PALETTE if hue else None, order=data[column].value_counts().index)
    ax.set_xlabel("Count")
    ax.set_ylabel(column)
    return _finish(fig, f"Counts of {column}")


def bar_chart(df: pd.DataFrame, x: str, y: str, agg: str = "mean") -> plt.Figure:
    """Aggregate ``y`` by ``x`` and draw a bar chart."""
    data = df.groupby(x, dropna=False)[y].agg(agg).sort_values(ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(7, 4))
    data.plot(kind="bar", ax=ax, color=sns.color_palette(PALETTE, len(data)))
    ax.set_ylabel(f"{agg} of {y}")
    ax.set_xlabel(x)
    return _finish(fig, f"{agg.title()} of {y} by {x}")


def pie_chart(df: pd.DataFrame, column: str, top_n: int = 8) -> plt.Figure:
    """Share of each category in one column."""
    counts = df[column].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.pie(counts.values, labels=[str(i).strip() for i in counts.index], autopct="%1.1f%%", startangle=90, colors=sns.color_palette(PALETTE, len(counts)))
    ax.axis("equal")
    return _finish(fig, f"Share of categories in {column}")


def box_plot(df: pd.DataFrame, column: str, by: str | None = None) -> plt.Figure:
    """Box plot of a numeric column, optionally per group."""
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.boxplot(data=df, x=by, y=column, ax=ax, hue=by, palette=PALETTE if by else None, legend=False)
    ax.set_ylabel(column)
    return _finish(fig, f"{column}" + (f" by {by}" if by else ""))


# --------------------------------------------------------------------------- #
# Bivariate and multivariate
# --------------------------------------------------------------------------- #
def scatter_plot(df: pd.DataFrame, x: str, y: str, hue: str | None = None) -> plt.Figure:
    """Scatter of two numeric columns with an optional colour grouping."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x=x, y=y, hue=hue, ax=ax, palette=PALETTE if hue else None, alpha=0.8)
    return _finish(fig, f"{y} vs {x}" + (f" coloured by {hue}" if hue else ""))


def line_chart(df: pd.DataFrame, x: str, y: str, hue: str | None = None) -> plt.Figure:
    """Line chart, mainly for time-ordered columns."""
    fig, ax = plt.subplots(figsize=(7, 4))
    data = df.sort_values(x)
    sns.lineplot(data=data, x=x, y=y, hue=hue, ax=ax, marker="o")
    return _finish(fig, f"{y} over {x}")


def correlation_heatmap(df: pd.DataFrame, method: str = "pearson", annot: bool = True) -> plt.Figure:
    """Heatmap of the correlation matrix of the numeric columns."""
    corr = df.select_dtypes(include=np.number).corr(method=method)
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(corr) + 2), max(5, 0.55 * len(corr) + 1)))
    sns.heatmap(corr, annot=annot, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8}, annot_kws={"size": 7})
    return _finish(fig, f"{method.title()} correlation matrix")


def missing_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Map of where the missing values are (column by row)."""
    fig, ax = plt.subplots(figsize=(max(7, 0.45 * df.shape[1] + 2), 4))
    sns.heatmap(df.isna().transpose(), cbar=False, cmap="viridis", ax=ax, yticklabels=True)
    ax.set_xlabel("Row index")
    ax.set_ylabel("Column")
    return _finish(fig, "Missing-value map (yellow = missing)")


def missing_bar(df: pd.DataFrame) -> plt.Figure:
    """Share of missing values per column, sorted."""
    share = (df.isna().mean() * 100).sort_values(ascending=False)
    share = share[share > 0]
    fig, ax = plt.subplots(figsize=(7, max(3, 0.28 * len(share) + 1.5)))
    if share.empty:
        ax.text(0.5, 0.5, "No missing values", ha="center", va="center")
        ax.axis("off")
    else:
        share.plot(kind="barh", ax=ax, color=sns.color_palette("flare", len(share)))
        ax.invert_yaxis()
        ax.set_xlabel("% missing")
    return _finish(fig, "Missing values by column")


def target_balance(df: pd.DataFrame, target: str) -> plt.Figure:
    """Count plot of the target classes with the percentage on each bar."""
    counts = df[target].value_counts()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar([str(i).strip() for i in counts.index], counts.values, color=sns.color_palette(PALETTE, len(counts)))
    total = counts.sum()
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value}\n({100 * value / total:.1f}%)", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Patients")
    ax.set_xlabel(target)
    ax.set_ylim(0, counts.max() * 1.2)
    return _finish(fig, f"Class balance of {target}")


def feature_importance_bar(names: Iterable[str], importances: Iterable[float], top_n: int = 15, title: str = "Feature importance") -> plt.Figure:
    """Horizontal bar chart of the most important features."""
    series = pd.Series(list(importances), index=list(names)).sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(series) + 1.5)))
    series.iloc[::-1].plot(kind="barh", ax=ax, color=sns.color_palette("mako", len(series)))
    ax.set_xlabel("Importance")
    return _finish(fig, title)


def confusion_matrix_plot(matrix: np.ndarray, labels: list[str]) -> plt.Figure:
    """Confusion matrix as a labelled heatmap."""
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    return _finish(fig, "Confusion matrix")


def roc_curve_plot(fpr: np.ndarray, tpr: np.ndarray, auc: float) -> plt.Figure:
    """ROC curve with the AUC in the legend."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="#2a6f97", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(loc="lower right")
    return _finish(fig, "ROC curve")


def model_comparison_bar(df: pd.DataFrame, metric: str = "f1_macro", name_col: str = "model") -> plt.Figure:
    """Bar chart comparing models on one metric, with error bars when available."""
    data = df.sort_values(metric, ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(3, 0.4 * len(data) + 1.5)))
    errors = data[f"{metric}_std"] if f"{metric}_std" in data.columns else None
    ax.barh(data[name_col], data[metric], xerr=errors, color=sns.color_palette("crest", len(data)))
    ax.set_xlabel(metric)
    ax.set_xlim(0, 1.05)
    return _finish(fig, f"Model comparison ({metric})")


def figure_to_bytes(fig: plt.Figure, fmt: str = "png", dpi: int = 150) -> bytes:
    """Serialise a figure so Streamlit can offer it as a download."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format=fmt, dpi=dpi, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def save_figure(fig: plt.Figure, path, dpi: int = 150) -> None:
    """Save a figure to disk (used by the notebook and the report builder)."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
