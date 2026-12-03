"""Shared paths and settings used by all scripts."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "twitter_dataset.csv"
CACHE_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

SEED = 42
N_FOLDS = 5

# Share of each training fold that is held back as validation data for early
# stopping of the LSTM. The test fold is never used for any training decision.
VALIDATION_SIZE = 0.1

LABEL_NAMES = {0: "negative", 1: "positive"}
