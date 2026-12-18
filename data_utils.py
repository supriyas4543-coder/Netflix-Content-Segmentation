"""Shared read-only dataset loading, checksum, and path utilities for Task 4."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd

TASK_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = TASK_DIR / "outputs"

# Known placeholder tokens that may represent missing values in string columns
PLACEHOLDER_TOKENS = ("not given", "unknown", "n/a", "na", "none", "-", "?", "")

# Primary clustering feature exclusion policy (Task 4 Milestone 1)
EXCLUDED_IDENTIFIER_AND_LEAKAGE_COLS = ("show_id", "title")
EXCLUDED_TEMPORAL_METADATA_COLS = ("date_added",)
EXCLUDED_HIGH_CARDINALITY_COLS = ("director",)
CANDIDATE_CLUSTERING_FEATURES = (
    "type",
    "listed_in",
    "country",
    "rating",
    "release_year",
    "duration",
)


def resolve_dataset_path() -> Path:
    """Resolve the read-only original Dataset.csv path across supported layouts."""
    candidates = [
        TASK_DIR.parents[1] / "dataset" / "Dataset.csv",  # ../../dataset/Dataset.csv from task_4 folder
        TASK_DIR.parent / "dataset" / "Dataset.csv",      # ../dataset/Dataset.csv
        TASK_DIR / "dataset" / "Dataset.csv",             # ./dataset/Dataset.csv (standalone clone)
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"Original dataset not found. Searched: {searched}")


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file to verify read-only integrity."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_outputs_dir() -> Path:
    """Ensure the Task 4 outputs directory exists and return its path."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUTS_DIR


def load_dataset_readonly() -> tuple[pd.DataFrame, Path, str]:
    """Load the original dataset in memory without modifying it."""
    dataset_path = resolve_dataset_path()
    sha256 = compute_file_sha256(dataset_path)
    df = pd.read_csv(dataset_path)
    return df, dataset_path, sha256


def normalize_text_series(series: pd.Series) -> pd.Series:
    """Normalize whitespace and non-breaking spaces without mutating NaNs."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace("\xa0", " ", regex=False)
        .str.strip()
    )


def is_placeholder_series(series: pd.Series) -> pd.Series:
    """Return a boolean mask for missing or placeholder-like values in a Series."""
    is_na = series.isna()
    stripped_lower = normalize_text_series(series).str.lower()
    return is_na | stripped_lower.isin(PLACEHOLDER_TOKENS)
