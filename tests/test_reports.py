"""Verification tests ensuring all report files, JSONs, and figures exist."""
import json
import pytest
from pathlib import Path
from src.config import REPORTS_DIR, FIGURES_DIR, GOLD_DIR, AUDIO_DIR

EXPECTED_JSONS = [
    "experiments.json",
    "department_metrics.json",
    "priority_metrics.json",
    "language_department_matrix.json",
    "calibration_metrics.json",
    "selective_prediction.json",
    "robustness_metrics.json",
    "pipeline_metrics.json",
    "efficiency_metrics.json",
    "error_analysis.json",
    "significance_test.json"
]

EXPECTED_FIGURES = [
    "model_comparison.png",
    "confusion_matrix_department.png",
    "confusion_matrix_priority.png",
    "language_department_heatmap.png",
    "reliability_diagram.png",
    "selective_prediction_curve.png",
    "latency_breakdown.png",
    "training_curves.png"
]

def test_all_report_jsons_exist_and_valid():
    for fname in EXPECTED_JSONS:
        p = REPORTS_DIR / fname
        assert p.exists(), f"Missing report JSON: {fname}"
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
            assert data is not None, f"Empty JSON in {fname}"

def test_all_report_figures_exist():
    for fig in EXPECTED_FIGURES:
        p = FIGURES_DIR / fig
        assert p.exists(), f"Missing report figure: {fig}"
        assert p.stat().st_size > 1000, f"Figure file suspiciously small: {fig}"

def test_curated_demo_cases_exist():
    p = GOLD_DIR / "curated_demo_cases.json"
    assert p.exists()
    with open(p, "r", encoding="utf-8") as f:
        cases = json.load(f)
        assert len(cases) == 12, "Must contain exactly 12 curated demo cases"

def test_audio_assets_exist():
    wavs = list(AUDIO_DIR.glob("*.wav"))
    assert len(wavs) >= 12, f"Expected at least 12 .wav files in {AUDIO_DIR}, found {len(wavs)}"
