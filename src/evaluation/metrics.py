"""Evaluation metrics: Department, Priority (QWK, MAE), per-language matrix, and Bootstrap significance."""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, cohen_kappa_score, mean_absolute_error
)
from src.config import DEPARTMENTS, PRIORITY_LEVELS, PRIORITY_ORDINAL, LANGUAGES

def evaluate_department_predictions(y_true: List[str], y_pred: List[str]) -> Dict:
    """Computes full department classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    per_class_p = precision_score(y_true, y_pred, labels=DEPARTMENTS, average=None, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, labels=DEPARTMENTS, average=None, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, labels=DEPARTMENTS, average=None, zero_division=0)
    
    cm = confusion_matrix(y_true, y_pred, labels=DEPARTMENTS)
    
    per_class_breakdown = {}
    for i, dept in enumerate(DEPARTMENTS):
        per_class_breakdown[dept] = {
            "precision": round(float(per_class_p[i]), 4),
            "recall": round(float(per_class_r[i]), 4),
            "f1": round(float(per_class_f1[i]), 4),
            "support": int(np.sum(np.array(y_true) == dept))
        }

    return {
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "per_class": per_class_breakdown,
        "confusion_matrix": cm.tolist(),
        "labels": DEPARTMENTS
    }

def evaluate_priority_predictions(y_true: List[str], y_pred: List[str]) -> Dict:
    """Computes Priority metrics: macro-F1, QWK, ordinal MAE, confusion matrix."""
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    
    # Ordinal mappings
    y_true_ord = np.array([PRIORITY_ORDINAL.get(p, 1) for p in y_true])
    y_pred_ord = np.array([PRIORITY_ORDINAL.get(p, 1) for p in y_pred])
    
    qwk = cohen_kappa_score(y_true_ord, y_pred_ord, weights="quadratic")
    mae = mean_absolute_error(y_true_ord, y_pred_ord)
    cm = confusion_matrix(y_true, y_pred, labels=PRIORITY_LEVELS)

    return {
        "macro_f1": round(float(macro_f1), 4),
        "quadratic_weighted_kappa": round(float(qwk), 4),
        "ordinal_mae": round(float(mae), 4),
        "confusion_matrix": cm.tolist(),
        "labels": PRIORITY_LEVELS
    }

def compute_language_department_matrix(df_test: pd.DataFrame, y_pred: List[str]) -> Dict:
    """Computes language x department F1 heatmap breakdown."""
    matrix = {}
    df_eval = df_test.copy()
    df_eval["pred"] = y_pred

    for lang in LANGUAGES:
        matrix[lang] = {}
        df_lang = df_eval[df_eval["language"] == lang]
        for dept in DEPARTMENTS:
            y_t_binary = (df_lang["department"] == dept).astype(int)
            y_p_binary = (df_lang["pred"] == dept).astype(int)
            f1 = f1_score(y_t_binary, y_p_binary, average="binary", zero_division=0)
            matrix[lang][dept] = round(float(f1), 4)

    return matrix

def paired_bootstrap_significance(
    y_true: List[str],
    y_pred_best: List[str],
    y_pred_second: List[str],
    n_resamples: int = 1000,
    seed: int = 42
) -> Dict:
    """
    Paired bootstrap hypothesis test (1000 resamples) between best and second-best model.
    Calculates empirical p-value and 95% confidence interval for macro-F1 delta.
    """
    np.random.seed(seed)
    n = len(y_true)
    y_true_arr = np.array(y_true)
    pred_best_arr = np.array(y_pred_best)
    pred_sec_arr = np.array(y_pred_second)

    f1_best = f1_score(y_true_arr, pred_best_arr, average="macro", zero_division=0)
    f1_second = f1_score(y_true_arr, pred_sec_arr, average="macro", zero_division=0)
    observed_delta = f1_best - f1_second

    deltas = []
    count_non_positive = 0

    for _ in range(n_resamples):
        boot_idx = np.random.choice(n, size=n, replace=True)
        b_true = y_true_arr[boot_idx]
        b_best = pred_best_arr[boot_idx]
        b_sec = pred_sec_arr[boot_idx]

        b_f1_best = f1_score(b_true, b_best, average="macro", zero_division=0)
        b_f1_sec = f1_score(b_true, b_sec, average="macro", zero_division=0)
        d = b_f1_best - b_f1_sec
        deltas.append(d)
        if d <= 0:
            count_non_positive += 1

    p_value = count_non_positive / n_resamples
    ci_lower = float(np.percentile(deltas, 2.5))
    ci_upper = float(np.percentile(deltas, 97.5))

    return {
        "observed_f1_delta": round(float(observed_delta), 4),
        "f1_best_model": round(float(f1_best), 4),
        "f1_second_best": round(float(f1_second), 4),
        "p_value": round(float(p_value), 4),
        "ci_95_lower": round(ci_lower, 4),
        "ci_95_upper": round(ci_upper, 4),
        "is_statistically_significant": bool(p_value < 0.05),
        "n_resamples": n_resamples
    }
