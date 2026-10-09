"""Configuration parameters, paths, and taxonomy definitions."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
AUDIO_DIR = DATA_DIR / "audio"
GOLD_DIR = DATA_DIR / "gold_reference"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
FEEDBACK_DB = ARTIFACTS_DIR / "feedback.json"

MLFLOW_TRACKING_URI = f"sqlite:///{BASE_DIR / 'mlruns.db'}"
MLFLOW_EXPERIMENT_NAME = "multilingual-complaint-routing"

LANGUAGES = ["en", "hi", "ta", "te", "bn", "mr"]
LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "ta": "Tamil",
    "te": "Telugu",
    "bn": "Bengali",
    "mr": "Marathi"
}

DEPARTMENTS = [
    "Water Supply & Sewage",
    "Electricity & Power",
    "Roads & Public Infrastructure",
    "Sanitation & Solid Waste",
    "Public Health & Vector Control",
    "Revenue & Municipal Administration"
]

PRIORITY_LEVELS = ["Low", "Medium", "High", "Critical"]
PRIORITY_ORDINAL = {name: idx for idx, name in enumerate(PRIORITY_LEVELS)}

DEFAULT_SEEDS = [42, 123, 999]
REVIEW_CONFIDENCE_THRESHOLD = 0.72

# Ensure required directories exist
for p in [RAW_DATA_DIR, PROCESSED_DATA_DIR, AUDIO_DIR, GOLD_DIR, REPORTS_DIR, FIGURES_DIR, ARTIFACTS_DIR, MODELS_DIR]:
    p.mkdir(parents=True, exist_ok=True)
