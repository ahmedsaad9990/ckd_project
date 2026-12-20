"""Headless test of the Streamlit app.

It drives the real app with Streamlit's AppTest harness, visits every section and
reports any exception, first on the CKD dataset and then on the second dataset
(Titanic) that was not used during development.

Usage
-----
    python scripts/test_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from streamlit.testing.v1 import AppTest  # noqa: E402

SECTIONS = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "EDA",
    "Visualization",
    "Data Preprocessing",
    "Machine Learning",
    "Export",
    "Patient prediction (CKD)",
]


def visit(at: AppTest, dataset: str, sections: list[str]) -> list[tuple[str, str]]:
    """Switch dataset, then open every section and collect failures."""
    failures: list[tuple[str, str]] = []
    at.sidebar.selectbox[0].set_value(dataset).run()
    if at.exception:
        return [(dataset, f"loading failed: {at.exception[0].value}")]

    for section in sections:
        at.sidebar.radio[0].set_value(section).run()
        if at.exception:
            failures.append((f"{dataset} / {section}", str(at.exception[0].value)))
        else:
            print(f"    ok   {dataset} / {section}")
    return failures


def main() -> None:
    """Run the whole suite and exit non-zero if anything failed."""
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=300)
    at.run()
    if at.exception:
        raise SystemExit(f"App failed to start: {at.exception[0].value}")

    failures = []
    print("CKD dataset:")
    failures += visit(at, "kidney.csv", SECTIONS)

    print("Second dataset (not used during development):")
    failures += visit(at, "titanic.csv", SECTIONS)

    # Train a model on the second dataset from the UI itself.
    print("Training on the second dataset from the UI:")
    at.sidebar.selectbox[0].set_value("titanic.csv").run()
    at.sidebar.radio[0].set_value("Machine Learning").run()
    for button in at.button:
        if button.label == "Train models":
            button.click().run()
            break
    if at.exception:
        failures.append(("titanic / Train models", str(at.exception[0].value)))
    else:
        tables = at.dataframe
        print(f"    ok   trained, {len(tables)} tables rendered")

    # Cleaning must work on the second dataset too.
    print("Cleaning on the second dataset:")
    at.sidebar.radio[0].set_value("Data Cleaning").run()
    for button in at.button:
        if button.label == "Apply cleaning":
            button.click().run()
            break
    if at.exception:
        failures.append(("titanic / Apply cleaning", str(at.exception[0].value)))
    else:
        print("    ok   cleaning applied")

    if failures:
        print("\nFAILURES")
        for where, message in failures:
            print(f"  {where}: {message}")
        raise SystemExit(1)
    print("\nAll sections rendered without exceptions on both datasets.")


if __name__ == "__main__":
    main()
