"""Unit tests for calibration ECE, selective prediction, and paired bootstrap significance."""
import numpy as np
import pytest
from src.pipeline.calibration import compute_ece, TemperatureScaler
from src.pipeline.selective import compute_accuracy_vs_coverage
from src.evaluation.metrics import paired_bootstrap_significance

def test_ece_computation():
    probs = np.array([
        [0.9, 0.1],
        [0.8, 0.2],
        [0.6, 0.4],
        [0.7, 0.3]
    ])
    labels = np.array([0, 0, 1, 0])
    ece, info = compute_ece(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0
    assert "bins" in info
    assert len(info["bins"]) == 5

def test_temperature_scaler():
    logits = np.array([
        [2.0, -1.0],
        [1.5, -0.5],
        [-1.0, 2.0],
        [1.8, -0.8]
    ])
    labels = np.array([0, 0, 1, 0])
    scaler = TemperatureScaler().fit(logits, labels)
    assert scaler.temperature > 0.0
    scaled = scaler.scale_probs(np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True))
    assert scaled.shape == logits.shape
    assert np.allclose(scaled.sum(axis=1), 1.0)

def test_selective_prediction():
    probs = np.array([
        [0.95, 0.05],
        [0.90, 0.10],
        [0.60, 0.40],
        [0.85, 0.15]
    ])
    labels = np.array([0, 0, 1, 0])
    res = compute_accuracy_vs_coverage(probs, labels, target_accuracy=0.90)
    assert "chosen_threshold" in res
    assert "coverage_at_threshold" in res
    assert "accuracy_at_threshold" in res
    assert 0.0 <= res["coverage_at_threshold"] <= 1.0

def test_paired_bootstrap_significance():
    y_true = ["A"] * 50 + ["B"] * 50
    # Model 1 has 95% accuracy
    y_pred1 = ["A"] * 48 + ["B"] * 2 + ["B"] * 47 + ["A"] * 3
    # Model 2 has 75% accuracy
    y_pred2 = ["A"] * 38 + ["B"] * 12 + ["B"] * 37 + ["A"] * 13

    res = paired_bootstrap_significance(y_true, y_pred1, y_pred2, n_resamples=200, seed=42)
    assert res["observed_f1_delta"] > 0
    assert res["p_value"] < 0.05
    assert res["is_statistically_significant"] is True
