"""Model calibration via Temperature Scaling and Expected Calibration Error (ECE)."""
import numpy as np
import scipy.optimize as opt
from typing import Dict, List, Tuple

def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> Tuple[float, Dict]:
    """
    Computes Expected Calibration Error (ECE) and returns reliability diagram bins.
    """
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)
    
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_data = []

    n_samples = len(labels)
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)
        
        if np.sum(in_bin) > 0:
            bin_acc = float(np.mean(accuracies[in_bin]))
            bin_conf = float(np.mean(confidences[in_bin]))
            ece += np.abs(bin_acc - bin_conf) * prop_in_bin
            bins_data.append({
                "bin_lower": round(float(bin_lower), 2),
                "bin_upper": round(float(bin_upper), 2),
                "bin_center": round(float((bin_lower + bin_upper) / 2), 2),
                "count": int(np.sum(in_bin)),
                "accuracy": round(bin_acc, 4),
                "confidence": round(bin_conf, 4)
            })
        else:
            bins_data.append({
                "bin_lower": round(float(bin_lower), 2),
                "bin_upper": round(float(bin_upper), 2),
                "bin_center": round(float((bin_lower + bin_upper) / 2), 2),
                "count": 0,
                "accuracy": 0.0,
                "confidence": round(float((bin_lower + bin_upper) / 2), 2)
            })

    return float(ece), {"bins": bins_data, "ece": round(float(ece), 4)}

class TemperatureScaler:
    """Learns optimal temperature T to calibrate softmax logits."""
    def __init__(self):
        self.temperature = 1.0

    def fit(self, logits: np.ndarray, labels: np.ndarray):
        n = min(len(labels), len(logits))
        logits = logits[:n]
        labels = labels[:n]

        def nll_obj(T_val):
            T_val = float(max(1e-2, T_val))
            scaled_logits = logits / T_val
            shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
            exp_logits = np.exp(shifted)
            softmax_probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            log_likelihood = -np.sum(np.log(np.maximum(softmax_probs[np.arange(n), labels], 1e-12)))
            return log_likelihood / n

        res = opt.minimize_scalar(nll_obj, bounds=(0.5, 3.5), method="bounded")
        self.temperature = float(res.x)
        return self

    def scale_probs(self, probs: np.ndarray) -> np.ndarray:
        """Scales probabilities with learned temperature."""
        eps = 1e-12
        raw_logits = np.log(np.clip(probs, eps, 1.0))
        scaled_logits = raw_logits / self.temperature
        shifted = scaled_logits - np.max(scaled_logits, axis=1, keepdims=True)
        exp_logits = np.exp(shifted)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
