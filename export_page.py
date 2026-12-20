"""Export section: download the data, the results, the charts and a report."""
from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st

from .. import config, data_loader, eda, reporting, visualization as vz
from . import state


def _collect_figures(df: pd.DataFrame, target: str | None) -> list[tuple[str, bytes]]:
    """Rebuild the key charts as PNG bytes so they can be zipped or put in the PDF."""
    figures: list[tuple[str, bytes]] = []
    try:
        figures.append(("Missing values by column", vz.figure_to_bytes(vz.missing_bar(df))))
        figures.append(("Missing-value map", vz.figure_to_bytes(vz.missing_heatmap(df))))
        numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if len(numeric) >= 2:
            figures.append(("Correlation heatmap", vz.figure_to_bytes(vz.correlation_heatmap(df, annot=len(numeric) <= 12))))
        if target and target in df.columns:
            figures.append((f"Class balance of {target}", vz.figure_to_bytes(vz.target_balance(df, target))))
            if numeric:
                figures.append((f"{numeric[0]} by {target}", vz.figure_to_bytes(vz.box_plot(df, numeric[0], target))))
    except Exception:  # charts are a bonus; a failure here must not block the exports
        pass
    return figures


def render() -> None:
    """Offer every download the requirements list."""
    raw = st.session_state.get("raw_df")
    df = state.get_data()
    if raw is None or df is None:
        st.info("Load a dataset from the sidebar to begin.")
        return

    st.subheader("Export & Download")
    target = st.session_state.get("target")

    data_tab, results_tab, figures_tab, report_tab = st.tabs(["Data", "Results", "Figures", "Report"])

    with data_tab:
        st.markdown("**Datasets**")
        st.download_button("Download the original data (CSV)", reporting.df_to_csv_bytes(raw), file_name="original_data.csv", mime="text/csv")
        st.download_button("Download the cleaned data (CSV)", reporting.df_to_csv_bytes(df), file_name="cleaned_data.csv", mime="text/csv")
        try:
            st.download_button(
                "Download the cleaned data (Excel)",
                reporting.df_to_excel_bytes(df),
                file_name="cleaned_data.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        except Exception as error:
            st.warning(f"Excel export is unavailable: {error}")

        st.markdown("**Column profile**")
        st.download_button("Download the column profile (CSV)", reporting.df_to_csv_bytes(data_loader.column_profile(df)), file_name="column_profile.csv", mime="text/csv")

    with results_tab:
        trained = st.session_state.get("trained")
        if not trained:
            st.info("Train models in the Machine Learning section first.")
        else:
            st.download_button("Cross-validation results (CSV)", reporting.df_to_csv_bytes(trained["cv_table"]), file_name="cross_validation_results.csv", mime="text/csv")
            st.download_button("Test results (CSV)", reporting.df_to_csv_bytes(trained["test_table"]), file_name="test_results.csv", mime="text/csv")
            if trained["task"] == "classification":
                st.download_button(
                    "Classification report (CSV)",
                    reporting.df_to_csv_bytes(trained["result"]["report"]),
                    file_name="classification_report.csv",
                    mime="text/csv",
                )
        model_path = config.MODEL_PATH
        if model_path.exists():
            st.download_button("Trained model (joblib)", model_path.read_bytes(), file_name="best_model.joblib", mime="application/octet-stream")

    with figures_tab:
        figures = _collect_figures(df, target)
        if not figures:
            st.info("No figures could be generated for this dataset.")
        else:
            for title, png in figures:
                st.markdown(f"**{title}**")
                st.image(png)
            st.download_button(
                "Download all figures (zip)",
                reporting.zip_bytes({f"{i:02d}_{title.lower().replace(' ', '_')}.png": png for i, (title, png) in enumerate(figures, start=1)}),
                file_name="figures.zip",
                mime="application/zip",
            )

    with report_tab:
        trained = st.session_state.get("trained")
        context = {
            "dataset": st.session_state.get("data_name", "dataset"),
            "overview": data_loader.dataset_overview(df),
            "cleaning_log": st.session_state.get("cleaning_log") or [],
            "insights": eda.generate_insights(df, target),
            "preprocessing": st.session_state.get("preprocess_config") or {},
            "cv_table": trained["cv_table"] if trained else None,
            "test_table": trained["test_table"] if trained else None,
            "best_model": trained["best_name"] if trained else "",
            "best_metrics": {k: v for k, v in (trained["result"].items() if trained else []) if isinstance(v, float)},
            "figures": _collect_figures(df, target),
        }
        st.caption("The report is generated from the current session: the cleaning steps applied, the statistics computed and the models trained.")
        markdown = reporting.build_markdown_report(context)
        st.download_button("Download the report (Markdown)", markdown.encode("utf-8"), file_name="analysis_report.md", mime="text/markdown")
        if st.button("Generate the PDF report"):
            path = reporting.build_pdf_report(context, config.REPORT_DIR / "analysis_report.pdf")
            st.success(f"PDF written to {path}")
            st.download_button("Download the report (PDF)", path.read_bytes(), file_name="analysis_report.pdf", mime="application/pdf")
        with st.expander("Preview the Markdown report"):
            st.markdown(markdown)
