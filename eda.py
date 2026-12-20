"""Exploratory data analysis helpers.

Everything here is computed from the dataframe that is passed in, so the same
functions work for the CKD dataset and for any other table.  Statistical tests
are included because the requirements ask for "statistical analysis
techniques", not only charts.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------- #
# Descriptive statistics
# --------------------------------------------------------------------------- #
def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Mean, median, mode, standard deviation, min, quartiles, max, skew, kurtosis.

    One row per numeric column.  The mode is computed on the raw values, so it is
    the most frequent measurement (useful for the ordinal columns in this data).
    """
    rows = []
    for column in df.select_dtypes(include=np.number).columns:
        series = df[column].dropna()
        if series.empty:
            continue
        mode = series.mode()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        rows.append(
            {
                "column": column,
                "count": int(series.count()),
                "mean": series.mean(),
                "median": series.median(),
                "mode": mode.iloc[0] if not mode.empty else np.nan,
                "std": series.std(),
                "min": series.min(),
                "q1": q1,
                "q3": q3,
                "max": series.max(),
                "iqr": q3 - q1,
                "skew": series.skew(),
                "kurtosis": series.kurt(),
            }
        )
    return pd.DataFrame(rows).round(3)


def categorical_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Frequency table for every text/low-cardinality column."""
    rows = []
    for column in df.columns:
        series = df[column]
        if pd.api.types.is_numeric_dtype(series):
            continue
        counts = series.value_counts(dropna=True)
        if counts.empty:
            continue
        rows.append(
            {
                "column": column,
                "unique": int(series.nunique(dropna=True)),
                "top_value": counts.index[0],
                "top_count": int(counts.iloc[0]),
                "top_%": round(100 * counts.iloc[0] / len(series), 2),
                "missing": int(series.isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def frequency_table(df: pd.DataFrame, column: str, normalize: bool = False) -> pd.DataFrame:
    """Counts (and optionally percentages) for one column, missing included."""
    counts = df[column].value_counts(dropna=False).rename("count").to_frame()
    if normalize:
        counts["percent"] = (100 * counts["count"] / len(df)).round(2)
    counts.index.name = column
    return counts.reset_index()


# --------------------------------------------------------------------------- #
# Grouping
# --------------------------------------------------------------------------- #
def groupby_summary(df: pd.DataFrame, by: list[str], values: list[str], agg: str = "mean") -> pd.DataFrame:
    """Group-by with an aggregation, rounded for display."""
    if not by or not values:
        return pd.DataFrame()
    values = [v for v in values if v not in by]  # a column cannot be grouped and aggregated at once
    if not values:
        return pd.DataFrame()
    grouped = df.groupby(by, dropna=False)[values].agg(agg)
    return grouped.round(3).reset_index()


# --------------------------------------------------------------------------- #
# Correlation and statistical tests
# --------------------------------------------------------------------------- #
def correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Correlation matrix of the numeric columns."""
    numeric = df.select_dtypes(include=np.number)
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    return numeric.corr(method=method).round(3)


def top_correlated_pairs(corr: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """The strongest absolute correlations, without the duplicated triangle."""
    if corr.empty:
        return pd.DataFrame()
    pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .rename("correlation")
        .reset_index()
    )
    pairs.columns = ["feature_1", "feature_2", "correlation"]
    pairs["abs_correlation"] = pairs["correlation"].abs()
    return pairs.sort_values("abs_correlation", ascending=False).head(n).drop(columns="abs_correlation").reset_index(drop=True)


def chi_square_test(df: pd.DataFrame, categorical: str, target: str) -> dict[str, Any]:
    """Chi-square test of independence between a categorical column and the target.

    Also returns Cramer's V, which measures the strength of the association
    (0 = none, 1 = perfect), because a small p-value alone does not say how
    strong the relationship is.
    """
    table = pd.crosstab(df[categorical], df[target])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"test": "chi2", "statistic": np.nan, "p_value": np.nan, "cramers_v": np.nan}
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1))) if n else np.nan
    return {"test": "chi2", "statistic": round(float(chi2), 3), "p_value": float(p), "cramers_v": round(float(v), 3), "dof": int(dof)}


def numeric_vs_target_test(df: pd.DataFrame, feature: str, target: str) -> dict[str, Any]:
    """Compare a numeric feature across the two target groups.

    Uses the Mann-Whitney U test (non-parametric, safe for the skewed clinical
    measurements in this dataset) and reports the median of each group.
    """
    groups = [g[feature].dropna().to_numpy() for _, g in df.groupby(target, dropna=True)]
    if len(groups) != 2 or min(len(g) for g in groups) < 3:
        return {"test": "mannwhitney", "statistic": np.nan, "p_value": np.nan}
    statistic, p = stats.mannwhitneyu(groups[0], groups[1], alternative="two-sided")
    labels = [str(k) for k in df[target].dropna().unique()[:2]]
    return {
        "test": "mannwhitney",
        "statistic": round(float(statistic), 3),
        "p_value": float(p),
        f"median_{labels[0]}": round(float(np.median(groups[0])), 3),
        f"median_{labels[1]}": round(float(np.median(groups[1])), 3),
    }


def target_association_table(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Rank every feature by how strongly it is associated with the target.

    Numeric features are tested with Mann-Whitney U, categorical ones with
    chi-square.  The table is what justifies feature selection in the report.
    """
    rows = []
    for column in df.columns:
        if column == target:
            continue
        series = df[column]
        if pd.api.types.is_numeric_dtype(series) and series.nunique() > 2:
            result = numeric_vs_target_test(df, column, target)
            rows.append({"feature": column, "type": "numeric", **result})
        else:
            result = chi_square_test(df, column, target)
            rows.append({"feature": column, "type": "categorical", **result})
    table = pd.DataFrame(rows)
    if "p_value" in table:
        table = table.sort_values("p_value", na_position="last").reset_index(drop=True)
    return table


def correlation_with_target(df: pd.DataFrame, target: str, method: str = "pearson") -> pd.Series:
    """Point-biserial style correlation of each numeric feature with a binary target."""
    numeric = df.select_dtypes(include=np.number)
    if target not in numeric.columns:
        return pd.Series(dtype=float)
    return numeric.corr(method=method)[target].drop(target).sort_values(key=abs, ascending=False).round(3)


def pca_explained_variance(df: pd.DataFrame, n_components: int = 5) -> pd.DataFrame:
    """Variance explained by the first principal components of the numeric block."""
    from sklearn.decomposition import PCA
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler

    numeric = df.select_dtypes(include=np.number).dropna(axis=1, how="all")
    if numeric.shape[1] < 2:
        return pd.DataFrame()
    matrix = SimpleImputer(strategy="median").fit_transform(numeric)
    matrix = StandardScaler().fit_transform(matrix)
    n = min(n_components, matrix.shape[1], matrix.shape[0])
    pca = PCA(n_components=n, random_state=42).fit(matrix)
    return pd.DataFrame(
        {
            "component": [f"PC{i + 1}" for i in range(n)],
            "explained_variance_%": (100 * pca.explained_variance_ratio_).round(2),
            "cumulative_%": (100 * np.cumsum(pca.explained_variance_ratio_)).round(2),
        }
    )


# --------------------------------------------------------------------------- #
# Written insights
# --------------------------------------------------------------------------- #
def generate_insights(df: pd.DataFrame, target: str | None = None, max_items: int = 8) -> list[str]:
    """Short, data-driven sentences for the EDA page and the report.

    Each sentence is computed from the data, so nothing here is a template claim
    that could contradict the actual numbers.
    """
    insights: list[str] = []
    missing = df.isna().mean().sort_values(ascending=False)
    if not missing.empty and missing.iloc[0] > 0:
        top = missing.head(3)
        listing = ", ".join(f"{c} ({v:.0%})" for c, v in top.items())
        insights.append(f"Missing values are concentrated in {listing}; {int(df.isna().sum().sum())} cells are empty in total.")

    duplicates = int(df.duplicated().sum())
    insights.append(f"The dataset has {len(df):,} rows and {df.shape[1]} columns, with {duplicates} duplicate rows.")

    if target is not None and target in df.columns:
        counts = df[target].value_counts(dropna=True)
        if len(counts) == 2:
            ratio = counts.iloc[0] / counts.iloc[-1]
            insights.append(
                f"The target '{target}' is imbalanced: {counts.index[0]} = {counts.iloc[0]} vs {counts.index[-1]} = {counts.iloc[-1]} "
                f"(ratio {ratio:.2f}:1), so accuracy alone would be misleading."
            )
        assoc = target_association_table(df, target)
        if not assoc.empty and "p_value" in assoc:
            strong = assoc.head(3)
            names = ", ".join(strong["feature"].astype(str))
            insights.append(f"The features most strongly associated with '{target}' are {names} (lowest p-values).")

    corr = correlation_matrix(df)
    pairs = top_correlated_pairs(corr, n=1)
    if not pairs.empty:
        row = pairs.iloc[0]
        insights.append(f"The strongest pair of correlated numeric features is {row['feature_1']} and {row['feature_2']} (r = {row['correlation']:.2f}).")

    numeric = df.select_dtypes(include=np.number)
    if not numeric.empty:
        skew = numeric.skew().abs().sort_values(ascending=False)
        if not skew.empty and skew.iloc[0] > 1:
            insights.append(f"{skew.index[0]} is strongly skewed (skew = {numeric[skew.index[0]].skew():.2f}); median-based summaries describe it better than the mean.")
    return insights[:max_items]
