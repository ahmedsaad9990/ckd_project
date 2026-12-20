"""Project-wide constants and file-system paths.

Every path is resolved relative to the project root so the code works the same
in Colab (after uploading the folder), on Windows and on Linux.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = ROOT_DIR / "data"
MODEL_DIR: Path = ROOT_DIR / "models"
REPORT_DIR: Path = ROOT_DIR / "reports"
FIG_DIR: Path = REPORT_DIR / "figures"

DEFAULT_DATASET: Path = DATA_DIR / "kidney.csv"
SECOND_DATASET: Path = DATA_DIR / "titanic.csv"
MODEL_PATH: Path = MODEL_DIR / "best_model.joblib"
MODEL_META_PATH: Path = MODEL_DIR / "model_metadata.json"

# --------------------------------------------------------------------------- #
# Modelling defaults (kept in one place so every run is reproducible)
# --------------------------------------------------------------------------- #
RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5

#: Column that holds the diagnosis in the CKD dataset.
CKD_TARGET: str = "class"
#: Positive class of the CKD dataset (used for the clinical prediction panel).
CKD_POSITIVE_LABEL: str = "ckd"

#: Strings that usually mean "no value" but are not read as NaN by pandas.
MISSING_TOKENS: tuple[str, ...] = (
    "", " ", "?", "??", "n/a", "na", "nan", "none", "null", "-", "--", ".", "unknown",
)

#: A text column with at most this many distinct values is treated as categorical
#: when we normalise letter case during cleaning.
MAX_CATEGORY_CARDINALITY: int = 30

#: A text column is converted to numbers when at least this share of its
#: non-missing values can be parsed as numbers.
NUMERIC_COERCION_THRESHOLD: float = 0.95


def ensure_dirs() -> None:
    """Create the output folders if they do not exist yet."""
    for folder in (DATA_DIR, MODEL_DIR, REPORT_DIR, FIG_DIR):
        folder.mkdir(parents=True, exist_ok=True)
