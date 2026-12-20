"""Optional clinical plausibility rules for the CKD dataset.

This module is deliberately separate from the generic cleaning code: the
functions below accept a dictionary of ranges, so the *logic* stays
dataset-independent while the *values* below are specific to the UCI Chronic
Kidney Disease dataset.  The Streamlit app exposes them behind an explicit
checkbox, and they are off by default.

Values outside a range are not deleted silently: they are flagged, and the
caller decides whether to treat them as missing.
"""
from __future__ import annotations

import pandas as pd

#: column -> (min, max, unit, comment)
CKD_CLINICAL_RANGES: dict[str, tuple[float, float, str, str]] = {
    "age": (1, 110, "years", "age in years"),
    "bp": (40, 200, "mm Hg", "blood pressure"),
    "sg": (1.000, 1.030, "ratio", "urine specific gravity"),
    "al": (0, 5, "grade", "albumin 0-5 ordinal scale"),
    "su": (0, 5, "grade", "sugar 0-5 ordinal scale"),
    "bgr": (20, 600, "mg/dL", "blood glucose random"),
    "bu": (1, 400, "mg/dL", "blood urea"),
    "sc": (0.2, 30, "mg/dL", "serum creatinine"),
    "sod": (100, 170, "mEq/L", "sodium - values below 100 are unit errors"),
    "pot": (1.5, 9.0, "mEq/L", "potassium - values above 9 are unit errors"),
    "hemo": (3, 20, "g/dL", "haemoglobin"),
    "pcv": (5, 60, "%", "packed cell volume"),
    "wbcc": (1500, 30000, "cells/cmm", "white blood cell count"),
    "rbcc": (1.5, 8.5, "millions/cmm", "red blood cell count"),
}


def check_ranges(df: pd.DataFrame, ranges: dict[str, tuple[float, float, str, str]]) -> pd.DataFrame:
    """Return one row per (column, out-of-range value) found in ``df``.

    The result has the columns ``column``, ``n_out_of_range``, ``min``, ``max``,
    ``rule`` and ``examples``.  Only columns present in ``df`` are checked.
    """
    rows = []
    for column, (low, high, unit, note) in ranges.items():
        if column not in df.columns or not pd.api.types.is_numeric_dtype(df[column]):
            continue
        series = df[column].dropna()
        if series.empty:
            continue
        mask = (series < low) | (series > high)
        if mask.any():
            rows.append(
                {
                    "column": column,
                    "n_out_of_range": int(mask.sum()),
                    "min": low,
                    "max": high,
                    "rule": f"{note} [{low}-{high} {unit}]",
                    "examples": ", ".join(f"{v:g}" for v in series[mask].unique()[:5]),
                }
            )
    return pd.DataFrame(rows, columns=["column", "n_out_of_range", "min", "max", "rule", "examples"])


def flag_ranges(
    df: pd.DataFrame,
    ranges: dict[str, tuple[float, float, str, str]],
    as_missing: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag (or blank out) values outside plausible clinical ranges.

    Parameters
    ----------
    df : pandas.DataFrame
        Data to check. It is copied, never modified in place.
    ranges : dict
        Mapping ``column -> (min, max, unit, comment)``.
    as_missing : bool, default True
        When True the out-of-range cells are set to NaN so that the imputer in
        the modelling pipeline fills them; when False they are only reported.

    Returns
    -------
    (dataframe, report) : the cleaned copy and the report from :func:`check_ranges`.
    """
    out = df.copy()
    report = check_ranges(out, ranges)
    if as_missing:
        for _, row in report.iterrows():
            column, low, high = row["column"], row["min"], row["max"]
            mask = (out[column] < low) | (out[column] > high)
            out.loc[mask, column] = pd.NA
    return out, report
