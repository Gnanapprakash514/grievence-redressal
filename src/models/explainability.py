"""Explainability engine: token attribution and word importance highlighter."""
import re
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple

def explain_prediction(text: str, predict_proba_fn, classes: List[str], top_k: int = 5) -> Dict:
    """
    Computes local feature importance via leave-one-out word perturbation.
    Returns:
    - predicted_class: name of predicted class
    - confidence: float confidence
    - top_words: list of (word, importance_score)
    - highlighted_html: string HTML snippet with styled yellow/green span highlights
    """
    words = re.findall(r"\S+", text)
    if not words:
        return {"predicted_class": "Unknown", "confidence": 0.0, "top_words": [], "highlighted_html": text}

    df_orig = pd.DataFrame([{"text": text, "translated_text": text}])
    base_probs = predict_proba_fn(df_orig)[0]
    best_idx = int(np.argmax(base_probs))
    pred_class = classes[best_idx]
    base_score = float(base_probs[best_idx])

    if len(words) <= 1:
        return {
            "predicted_class": pred_class,
            "confidence": base_score,
            "top_words": [(words[0], 1.0)],
            "highlighted_html": f"<mark style='background-color:#ffeeba;'>{words[0]}</mark>"
        }

    # Measure sensitivity: drop in predicted probability when word is removed
    importance_scores = []
    perturbed_texts = []
    for i in range(len(words)):
        subset = words[:i] + words[i+1:]
        perturbed_texts.append(" ".join(subset))

    perturbed_dfs = pd.DataFrame([{"text": t, "translated_text": t} for t in perturbed_texts])
    perturbed_probs = predict_proba_fn(perturbed_dfs)

    for i, word in enumerate(words):
        p_drop = max(0.0, base_score - float(perturbed_probs[i][best_idx]))
        importance_scores.append((word, p_drop))

    # Normalize scores
    max_drop = max([s for _, s in importance_scores] + [1e-5])
    normalized = [(w, score / max_drop) for w, score in importance_scores]

    # Generate HTML with highlighted marks
    html_spans = []
    for w, norm_s in normalized:
        if norm_s > 0.35:
            alpha = min(0.85, 0.2 + norm_s * 0.6)
            html_spans.append(f"<span style='background-color: rgba(255, 193, 7, {alpha:.2f}); padding: 2px 4px; border-radius: 4px; font-weight: bold;'>{w}</span>")
        else:
            html_spans.append(w)
    
    highlighted_html = " ".join(html_spans)

    sorted_words = sorted(importance_scores, key=lambda x: x[1], reverse=True)[:top_k]
    return {
        "predicted_class": pred_class,
        "confidence": round(base_score, 4),
        "top_words": [(w, round(s, 4)) for w, s in sorted_words],
        "highlighted_html": highlighted_html
    }
