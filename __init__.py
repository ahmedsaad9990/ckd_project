"""Source package for the Chronic Kidney Disease prediction project.

Modules
-------
config          Project-wide constants and paths.
data_loader     Reading CSV/Excel files and profiling a dataframe.
cleaning        Data quality inspection and cleaning operations.
domain_rules    Optional clinical plausibility ranges for the CKD dataset.
eda             Statistical analysis helpers.
visualization   Chart builders shared by the notebook and the Streamlit app.
preprocessing   Leakage-free preprocessing pipelines (impute/encode/scale/select/resample).
modeling        Model registry, tuning, evaluation, ensembles and persistence.
reporting       Export helpers: CSV/Excel, metrics, Markdown and PDF reports.
"""

__version__ = "1.0.0"
