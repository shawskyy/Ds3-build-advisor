"""Central place for project paths.

Every module imports its paths from here instead of hard-coding strings,
so the layout can change in one place.
"""

from pathlib import Path

# This file lives at <root>/src/ds3_build_advisor/config.py, so the project
# root is three levels up (config.py -> ds3_build_advisor -> src -> root).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"  # untouched API responses
INTERIM_DATA_DIR = DATA_DIR / "interim"  # parsed, anonymised, not yet cleaned
PROCESSED_DATA_DIR = DATA_DIR / "processed"  # cleaned datasets used for training

MODELS_DIR = PROJECT_ROOT / "models"  # trained model artifacts
