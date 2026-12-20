"""Data quality inspection and cleaning operations.

The functions here never learn anything from the data that would need to be
fitted later (no imputation statistics used for modelling, no scaling).  They
fix problems that are properties of a single cell: stray whitespace, hidden
tabs, sentinel strings that mean "missing", wrong dtypes, duplicate rows and
impossible values.

Imputation *is* offered, but only as an exploratory / export helper; the
machine-learning pipeline in :mod:`src.preprocessing` always does its own
imputation inside the cross-validation folds so that no information leaks from
the validation rows.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Individual checks
# --------------------------------------------------------------------------- #
def count_whitespace_issues(df: pd.DataFrame) -> pd.DataFrame:
    """Count cells whose text has leading/trailing whitespace or hidden tabs.

    Returns one row per affected column with the number of affected cells and a
    few examples written in ``repr`` form so the invisible characters show.
    """
    rows = []
    for column in df.columns:
        if df[column].dtype != object:
            continue
        series = df[column].dropna().astype(str)
        if series.empty:
            continue
        mask = series != series.str.strip()
        if mask.any():
            rows.append(
                {
                    "column": column,
                    "cells_affected": int(mask.sum()),
                    "examples": ", ".join(repr(v) for v in series[mask].unique()[:3]),
                }
            )
    return pd.DataFrame(rows, columns=["column", "cells_affected", "examples"])


def replace_missing_tokens(df: pd.DataFrame, extra_tokens: tuple[str, ...] | None = None) -> tuple[pd.DataFrame, int]:
    """Turn sentinel strings (``?``, ``N/A``, ``-`` ...) into real ``NaN``.

    Returns the new dataframe and the number of cells that were replaced.
    """
    tokens = set(t.lower() for t in config.MISSING_TOKENS)
    if extra_tokens:
        tokens |= {t.lower() for t in extra_tokens}

    out = df.copy()
    replaced = 0
    for column in out.columns:
        if out[column].dtype != object:
            continue
        series = out[column]
        mask = series.map(lambda v: isinstance(v, str) and v.strip().lower() in tokens)
        replaced += int(mask.sum())
        if mask.any():
            out.loc[mask, column] = np.nan
    return out, replaced


def _count_changes(series: pd.Series, cleaned: pd.Series) -> int:
    """Count cells whose text really changed, ignoring missing values.

    Comparing with ``!=`` directly would count every NaN as a change because
    ``NaN != NaN`` is True in Python, which would over-report the cleaning log.
    """
    left = series.astype(object).where(series.notna(), "")
    right = cleaned.astype(object).where(cleaned.notna(), "")
    return int((left != right).sum())


def strip_whitespace(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip leading/trailing whitespace and collapse repeated inner spaces.

    This is what turns ``'ckd\\t'`` into ``'ckd'`` and ``'\\tno'`` into ``'no'``.
    """
    out = df.copy()
    changed = 0
    for column in out.columns:
        if out[column].dtype != object:
            continue
        series = out[column]
        cleaned = series.map(lambda v: " ".join(str(v).split()) if isinstance(v, str) else v)
        changed += _count_changes(series, cleaned)
        out[column] = cleaned
    return out, changed


def normalise_case(df: pd.DataFrame, max_cardinality: int = config.MAX_CATEGORY_CARDINALITY) -> tuple[pd.DataFrame, int]:
    """Lower-case the values of low-cardinality text columns.

    Only columns with at most ``max_cardinality`` distinct values are touched, so
    free-text and identifier columns (names, ticket numbers) keep their case.
    """
    out = df.copy()
    changed = 0
    for column in out.columns:
        if out[column].dtype != object:
            continue
        series = out[column]
        if series.nunique(dropna=True) > max_cardinality:
            continue
        cleaned = series.map(lambda v: v.lower() if isinstance(v, str) else v)
        changed += _count_changes(series, cleaned)
        out[column] = cleaned
    return out, changed


def coerce_numeric_columns(df: pd.DataFrame, threshold: float = config.NUMERIC_COERCION_THRESHOLD) -> tuple[pd.DataFrame, list[str]]:
    """Convert text columns that are really numbers.

    A column is converted when at least ``threshold`` of its non-missing values
    parse as numbers.  Values that fail to parse become ``NaN``.
    """
    out = df.copy()
    converted: list[str] = []
    for column in out.columns:
        if out[column].dtype != object:
            continue
        series = out[column].dropna()
        if series.empty:
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().mean() >= threshold:
            out[column] = pd.to_numeric(out[column], errors="coerce")
            converted.append(column)
    return out, converted


def drop_duplicate_rows(df: pd.DataFrame, keep: str = "first") -> tuple[pd.DataFrame, int]:
    """Remove exact duplicate rows and report how many were removed."""
    n_before = len(df)
    out = df.drop_duplicates(keep=keep).reset_index(drop=True)
    return out, n_before - len(out)


def drop_high_missing_columns(df: pd.DataFrame, threshold: float = 0.5) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns whose missing share is above ``threshold`` (0-1)."""
    to_drop = [c for c in df.columns if df[c].isna().mean() > threshold]
    return df.drop(columns=to_drop), to_drop


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #
def outlier_table(df: pd.DataFrame, method: str = "iqr", factor: float = 1.5, z_threshold: float = 3.0) -> pd.DataFrame:
    """Count outliers per numeric column using the IQR rule or the Z-score rule.

    Returns a table with the bounds used, the number of outliers and the share of
    the column they represent, so the choice of treatment can be justified.
    """
    rows = []
    for column in df.select_dtypes(include=np.number).columns:
        series = df[column].dropna()
        if len(series) < 5:
            continue
        if method == "zscore":
            mean, std = series.mean(), series.std(ddof=0)
            if std == 0 or np.isnan(std):
                continue
            low, high = mean - z_threshold * std, mean + z_threshold * std
        else:
            q1, q3 = series.quantile(0.25), series.quantile(0.75)
            iqr = q3 - q1
            low, high = q1 - factor * iqr, q3 + factor * iqr
        n_out = int(((series < low) | (series > high)).sum())
        rows.append(
            {
                "column": column,
                "lower_bound": round(float(low), 3),
                "upper_bound": round(float(high), 3),
                "n_outliers": n_out,
                "pct": round(100 * n_out / len(series), 2),
            }
        )
    return pd.DataFrame(rows)


def _bounds(series: pd.Series, method: str, factor: float, z_threshold: float) -> tuple[float, float]:
    """Return the lower/upper outlier bound for one numeric series."""
    if method == "zscore":
        mean, std = series.mean(), series.std(ddof=0)
        return mean - z_threshold * std, mean + z_threshold * std
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def clip_outliers(df: pd.DataFrame, columns: list[str], method: str = "iqr", factor: float = 1.5, z_threshold: float = 3.0) -> tuple[pd.DataFrame, int]:
    """Winsorise: pull outliers back to the bound instead of deleting the row."""
    out = df.copy()
    clipped = 0
    for column in columns:
        series = out[column].dropna()
        if series.empty:
            continue
        low, high = _bounds(series, method, factor, z_threshold)
        mask = (out[column] < low) | (out[column] > high)
        clipped += int(mask.sum())
        out[column] = out[column].clip(lower=low, upper=high)
    return out, clipped


def remove_outlier_rows(df: pd.DataFrame, columns: list[str], method: str = "iqr", factor: float = 1.5, z_threshold: float = 3.0) -> tuple[pd.DataFrame, int]:
    """Drop rows that contain at least one outlier in the given columns."""
    keep = pd.Series(True, index=df.index)
    for column in columns:
        low, high = _bounds(df[column], method, factor, z_threshold)
        keep &= ~((df[column] < low) | (df[column] > high))
    n_removed = int((~keep).sum())
    return df[keep].reset_index(drop=True), n_removed


# --------------------------------------------------------------------------- #
# Imputation (exploratory only - see the module docstring)
# --------------------------------------------------------------------------- #
def impute_simple(
    df: pd.DataFrame,
    numeric_strategy: str = "median",
    categorical_strategy: str = "mode",
    constant_value: str = "missing",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fill missing values with simple statistics.

    Returns the filled dataframe and a dictionary describing what was used per
    column, so the operation can be reported and reproduced.
    """
    out = df.copy()
    fills: dict[str, Any] = {}
    for column in out.columns:
        if not out[column].isna().any():
            continue
        if pd.api.types.is_numeric_dtype(out[column]):
            if numeric_strategy == "mean":
                value = out[column].mean()
            elif numeric_strategy == "zero":
                value = 0
            else:
                value = out[column].median()
        else:
            if categorical_strategy == "constant":
                value = constant_value
            else:
                mode = out[column].mode(dropna=True)
                value = mode.iloc[0] if not mode.empty else constant_value
        out[column] = out[column].fillna(value)
        fills[column] = round(float(value), 4) if isinstance(value, (np.floating, float)) else value
    return out, fills


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #
def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column quality table used by the app's cleaning page and the report."""
    report = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": [str(t) for t in df.dtypes],
            "missing": df.isna().sum().values,
            "missing_%": (100 * df.isna().mean()).round(2).values,
            "unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    whitespace = count_whitespace_issues(df)
    ws_map = dict(zip(whitespace["column"], whitespace["cells_affected"])) if not whitespace.empty else {}
    report["whitespace_issues"] = report["column"].map(ws_map).fillna(0).astype(int)

    outliers = outlier_table(df)
    out_map = dict(zip(outliers["column"], outliers["n_outliers"])) if not outliers.empty else {}
    report["outliers_iqr"] = report["column"].map(out_map).fillna(0).astype(int)
    return report


def quality_score(df: pd.DataFrame) -> float:
    """A 0-100 completeness/consistency score shown on the dashboard.

    It is a simple, explainable heuristic: 70 % weight on the share of cells that
    are present, 20 % on the share of rows that are not duplicates and 10 % on the
    share of columns free of stray whitespace.
    """
    if df.empty:
        return 0.0
    completeness = 1 - df.isna().to_numpy().mean()
    uniqueness = 1 - (df.duplicated().sum() / max(len(df), 1))
    whitespace = count_whitespace_issues(df)
    clean_cols = 1 - (len(whitespace) / max(df.shape[1], 1))
    return round(100 * (0.7 * completeness + 0.2 * uniqueness + 0.1 * clean_cols), 1)


# --------------------------------------------------------------------------- #
# One call that runs the selected cleaning steps
# --------------------------------------------------------------------------- #
def clean_dataframe(df: pd.DataFrame, options: dict[str, Any] | None = None) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Apply the selected cleaning operations and return (data, log).

    Parameters
    ----------
    df : pandas.DataFrame
        Raw data.
    options : dict, optional
        Any of the keys below; missing keys keep the defaults.

        ``replace_missing_tokens`` (bool, default True)
        ``strip_whitespace`` (bool, default True)
        ``normalise_case`` (bool, default True)
        ``coerce_numeric`` (bool, default True)
        ``drop_duplicates`` (bool, default True)
        ``drop_high_missing`` (float or None, default None) - fraction threshold
        ``outliers`` (dict or None) - ``{"method": "iqr"|"zscore", "factor": 1.5,
            "action": "flag"|"clip"|"remove", "columns": [...]}``
        ``impute`` (dict or None) - ``{"numeric": "median", "categorical": "mode"}``
        ``range_rules`` (dict or None) - column -> (min, max, unit, note)

    Returns
    -------
    (dataframe, log) : the cleaned data and a list of
        ``{"step", "detail", "affected"}`` dictionaries for the UI and the report.
    """
    options = options or {}
    out = df.copy()
    log: list[dict[str, Any]] = []

    if options.get("replace_missing_tokens", True):
        out, n = replace_missing_tokens(out)
        log.append({"step": "Sentinel strings -> NaN", "detail": "Replaced ?, N/A, -, 'null', 'None' and similar with a real missing value", "affected": f"{n} cells"})

    if options.get("strip_whitespace", True):
        out, n = strip_whitespace(out)
        log.append({"step": "Whitespace normalisation", "detail": "Stripped leading/trailing spaces, tabs and repeated inner spaces", "affected": f"{n} cells"})

    if options.get("normalise_case", True):
        out, n = normalise_case(out)
        log.append({"step": "Category case normalisation", "detail": "Lower-cased low-cardinality text columns so 'Yes' and 'yes' count as one category", "affected": f"{n} cells"})

    if options.get("coerce_numeric", True):
        out, cols = coerce_numeric_columns(out)
        log.append({"step": "Type conversion", "detail": "Text columns that are really numeric were converted", "affected": ", ".join(cols) if cols else "none"})

    if options.get("range_rules"):
        from .domain_rules import flag_ranges  # local import keeps the dependency optional

        out, report = flag_ranges(out, options["range_rules"], as_missing=True)
        affected = ", ".join(f"{r.column} ({r.n_out_of_range})" for r in report.itertuples()) if not report.empty else "none"
        log.append({"step": "Plausibility rules", "detail": "Values outside the clinical reference range were set to missing", "affected": affected})

    if options.get("drop_duplicates", True):
        out, n = drop_duplicate_rows(out)
        log.append({"step": "Duplicate rows", "detail": "Removed exact duplicate records", "affected": f"{n} rows"})

    if options.get("drop_high_missing"):
        out, dropped = drop_high_missing_columns(out, float(options["drop_high_missing"]))
        log.append({"step": "High-missing columns", "detail": f"Dropped columns with more than {options['drop_high_missing']:.0%} missing values", "affected": ", ".join(dropped) or "none"})

    outlier_cfg = options.get("outliers")
    if outlier_cfg and outlier_cfg.get("columns"):
        action = outlier_cfg.get("action", "flag")
        method = outlier_cfg.get("method", "iqr")
        factor = float(outlier_cfg.get("factor", 1.5))
        columns = list(outlier_cfg["columns"])
        if action == "clip":
            out, n = clip_outliers(out, columns, method=method, factor=factor)
            log.append({"step": "Outliers clipped", "detail": f"{method.upper()} rule, factor {factor}", "affected": f"{n} cells"})
        elif action == "remove":
            out, n = remove_outlier_rows(out, columns, method=method, factor=factor)
            log.append({"step": "Outlier rows removed", "detail": f"{method.upper()} rule, factor {factor}", "affected": f"{n} rows"})
        else:
            table = outlier_table(out, method=method, factor=factor)
            table = table[table["column"].isin(columns)]
            log.append({"step": "Outliers flagged", "detail": f"{method.upper()} rule, factor {factor}", "affected": f"{int(table['n_outliers'].sum())} cells"})

    impute_cfg = options.get("impute")
    if impute_cfg:
        out, fills = impute_simple(
            out,
            numeric_strategy=impute_cfg.get("numeric", "median"),
            categorical_strategy=impute_cfg.get("categorical", "mode"),
        )
        log.append({"step": "Missing values filled", "detail": f"Numeric: {impute_cfg.get('numeric', 'median')}, categorical: {impute_cfg.get('categorical', 'mode')} (exploratory view only)", "affected": f"{len(fills)} columns"})

    return out.reset_index(drop=True), log
