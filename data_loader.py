"""Reading datasets and describing their structure.

Nothing in this module knows the CKD dataset: every function works from the
dataframe itself (dtypes, cardinality, column names), which is what lets the
Streamlit app accept any CSV or Excel file without code changes.
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import IO, Any

import pandas as pd

from . import config


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _read_csv_any(source: Any) -> pd.DataFrame:
    """Read a CSV/TSV, sniffing the delimiter and trying two encodings.

    Falls back to a latin-1 read when UTF-8 decoding fails, which is common for
    files exported from old Windows tools.
    """
    for encoding in ("utf-8", "latin-1"):
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            sample = source.read(8192) if hasattr(source, "read") else None
            if hasattr(source, "seek"):
                source.seek(0)
            text = sample.decode(encoding, errors="strict") if isinstance(sample, bytes) else None
            sep = None
            if text:
                sep = max([",", ";", "\t", "|"], key=text.count) if any(c in text for c in ",;\t|") else ","
            return pd.read_csv(
                source,
                sep=sep or ",",
                encoding=encoding,
                skipinitialspace=True,
                keep_default_na=True,
                na_values=["?", "??", "n/a", "NA", "NaN", "nan", "None", "null", ""],
            )
        except (UnicodeDecodeError, pd.errors.ParserError):
            continue
    raise ValueError("Could not parse the file as CSV. Try saving it as UTF-8 CSV.")


def load_dataframe(source: str | Path | IO[bytes], filename: str | None = None) -> pd.DataFrame:
    """Load a CSV, TSV, Excel or JSON file into a dataframe.

    Parameters
    ----------
    source :
        A path, or a file-like object such as the one Streamlit's
        ``st.file_uploader`` returns.
    filename :
        Name used to detect the format when ``source`` is a file-like object.

    Returns
    -------
    pandas.DataFrame
        The raw data exactly as read, before any cleaning.
    """
    name = (filename or getattr(source, "name", "") or str(source)).lower()

    if name.endswith((".xlsx", ".xls", ".xlsm")):
        if hasattr(source, "seek"):
            source.seek(0)
        sheets = pd.read_excel(source, sheet_name=None)
        # Use the first sheet that actually contains data.
        for _, frame in sheets.items():
            if not frame.empty:
                return frame
        return next(iter(sheets.values()))

    if name.endswith(".json"):
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_json(source)

    if isinstance(source, (str, Path)):
        with open(source, "rb") as handle:
            return _read_csv_any(io.BytesIO(handle.read()))

    return _read_csv_any(source)


# --------------------------------------------------------------------------- #
# Structure and profiling
# --------------------------------------------------------------------------- #
def split_column_types(df: pd.DataFrame) -> dict[str, list[str]]:
    """Group column names into numeric, categorical, datetime and id-like.

    A column is "id-like" when almost every value is unique; those are excluded
    from modelling by default because they carry no generalisable signal.
    """
    numeric, categorical, datetime_cols, id_like = [], [], [], []
    n_rows = max(len(df), 1)

    for column in df.columns:
        series = df[column]
        if pd.api.types.is_datetime64_any_dtype(series):
            datetime_cols.append(column)
        elif pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
            # A numeric column that is really a code with one distinct value per row
            # (an identifier) is not a measurement.
            if series.nunique(dropna=True) / n_rows > 0.95 and series.nunique(dropna=True) > 50:
                id_like.append(column)
            else:
                numeric.append(column)
        else:
            if series.nunique(dropna=True) / n_rows > 0.95 and series.nunique(dropna=True) > 50:
                id_like.append(column)
            else:
                categorical.append(column)

    return {
        "numeric": numeric,
        "categorical": categorical,
        "datetime": datetime_cols,
        "id_like": id_like,
    }


def dataset_overview(df: pd.DataFrame) -> dict[str, Any]:
    """High-level facts about a dataframe, used by the dashboard and reports."""
    types = split_column_types(df)
    n_cells = max(df.shape[0] * df.shape[1], 1)
    missing_cells = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "numeric_columns": len(types["numeric"]),
        "categorical_columns": len(types["categorical"]),
        "datetime_columns": len(types["datetime"]),
        "id_like_columns": len(types["id_like"]),
        "missing_cells": missing_cells,
        "missing_pct": 100.0 * missing_cells / n_cells,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1_048_576),
        "types": types,
    }


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column: dtype, missingness, cardinality and a few examples."""
    rows = []
    for column in df.columns:
        series = df[column]
        examples = series.dropna().unique()[:3]
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "non_null": int(series.notna().sum()),
                "missing": int(series.isna().sum()),
                "missing_%": round(100.0 * series.isna().mean(), 2),
                "unique": int(series.nunique(dropna=True)),
                "examples": ", ".join(str(v).strip() for v in examples),
            }
        )
    return pd.DataFrame(rows)


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value table sorted from the most to the least incomplete column."""
    table = pd.DataFrame(
        {
            "column": df.columns,
            "missing": df.isna().sum().values,
            "missing_%": (100 * df.isna().mean()).round(2).values,
            "dtype": [str(t) for t in df.dtypes],
        }
    )
    return table.sort_values("missing", ascending=False).reset_index(drop=True)


def detect_target_candidate(df: pd.DataFrame) -> str | None:
    """Guess which column is the target, without hard-coding a dataset.

    Heuristics, in order:
      1. a column whose name is a common target name (class, target, label...);
      2. the last column, when it is binary (the usual layout of a supervised file);
      3. the first binary column;
      4. the last column, when it has few distinct values relative to the row count;
      5. the last column, as a last resort (it may be a regression target).
    Returns ``None`` only for an empty dataframe.  The app always shows the guess
    in a select box so the user can override it.
    """
    if df.shape[1] == 0:
        return None

    lowered = {str(c).lower(): c for c in df.columns}
    for name in ("class", "classification", "target", "label", "outcome", "diagnosis", "y"):
        if name in lowered:
            return lowered[name]

    last = df.columns[-1]
    if df[last].nunique(dropna=True) == 2:
        return last

    for column in df.columns:
        if df[column].nunique(dropna=True) == 2:
            return column

    if df[last].nunique(dropna=True) <= max(10, int(0.05 * len(df))):
        return last

    return last


def infer_task_type(series: pd.Series) -> str:
    """Return 'classification', 'regression' or 'unsupervised' for a target column."""
    values = series.dropna()
    if values.empty:
        return "unsupervised"
    if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
        return "classification"
    n_unique = values.nunique()
    if n_unique <= 2:
        return "classification"
    # Integer-valued with few distinct levels behaves like a class label;
    # a continuous measurement is a regression target.
    if n_unique <= 15 and float(values.mod(1).abs().sum()) == 0.0:
        return "classification"
    return "regression"


def feature_columns(df: pd.DataFrame, target: str | None) -> list[str]:
    """Every column except the target and the id-like ones."""
    types = split_column_types(df)
    drop = set(types["id_like"]) | set(types["datetime"])
    if target:
        drop.add(target)
    return [c for c in df.columns if c not in drop]


def preview_rows(df: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First ``n`` and last ``n`` records, as the requirements ask for."""
    return df.head(n), df.tail(n)
