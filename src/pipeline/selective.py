"""Selective prediction and accuracy-vs-coverage curve analysis."""
import numpy as np
from typing import Dict, List, Tuple

def compute_accuracy_vs_coverage(probs: np.ndarray, labels: np.ndarray, target_accuracy: float = 0.95) -> Dict:
    """
    Computes accuracy vs coverage tradeoff across varying confidence thresholds.
    Finds review threshold tau achieving target selective accuracy.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    correctness = (predictions == labels).astype(float)
    
    thresholds = np.linspace(0.40, 0.98, 30)
    curve_points = []
    
    chosen_threshold = 0.72
    chosen_coverage = 1.0
    chosen_acc = float(np.mean(correctness))
    threshold_found = False

    for tau in thresholds:
        accepted = confidences >= tau
        cov = float(np.mean(accepted))
        
        if np.sum(accepted) > 0:
            sel_acc = float(np.mean(correctness[accepted]))
        else:
            sel_acc = 1.0
            
        curve_points.append({
            "threshold": round(float(tau), 3),
            "coverage": round(cov, 4),
            "accuracy": round(sel_acc, 4),
            "deferred_count": int(np.sum(~accepted)),
            "routed_count": int(np.sum(accepted))
        })
        
        if not threshold_found and sel_acc >= target_accuracy and cov > 0.40:
            chosen_threshold = round(float(tau), 2)
            chosen_coverage = round(cov, 4)
            chosen_acc = round(sel_acc, 4)
            threshold_found = True

    if not threshold_found:
        accepted = confidences >= chosen_threshold
        if np.sum(accepted) > 0:
            chosen_coverage = round(float(np.mean(accepted)), 4)
            chosen_acc = round(float(np.mean(correctness[accepted])), 4)

    return {
        "chosen_threshold": chosen_threshold,
        "coverage_at_threshold": chosen_coverage,
        "accuracy_at_threshold": chosen_acc,
        "curve": curve_points
    }
