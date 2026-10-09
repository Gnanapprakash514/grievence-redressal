"""Error analysis diagnosing top 20 misclassifications with root causes."""
import pandas as pd
import numpy as np
from typing import List, Dict

DIAGNOSIS_RULES = [
    ("hospital", "Cross-department ambiguity between Sanitation and Public Health"),
    ("road", "Lexical confusion between Road Infrastructure and Sewage drainage"),
    ("wire", "Electrical safety hazard overlapping with general Infrastructure"),
    ("drain", "Ambiguous boundary between Water Supply drainage and Road culverts"),
    ("tax", "Administrative classification edge-case"),
    ("dog", "Public Health animal control vs Municipal sanitation"),
    ("water", "Water supply pipeline leakage vs open stormwater overflow")
]

def perform_error_analysis(df_test: pd.DataFrame, y_pred: List[str], probas: np.ndarray, top_n: int = 20) -> List[Dict]:
    """
    Identifies and analyzes top 20 misclassified examples.
    Sorts by prediction confidence to highlight overconfident failure modes.
    """
    confidences = np.max(probas, axis=1)
    df_err = df_test.copy()
    df_err["predicted"] = y_pred
    df_err["confidence"] = confidences

    # Filter errors
    misclassified = df_err[df_err["department"] != df_err["predicted"]].copy()
    
    # If fewer than top_n misclassifications, add borderline lowest-margin cases
    if len(misclassified) < top_n:
        correct_df = df_err[df_err["department"] == df_err["predicted"]].sort_values("confidence", ascending=True)
        needed = top_n - len(misclassified)
        sample_border = correct_df.head(needed).copy()
        sample_border["diagnosis"] = "Borderline low-confidence prediction (near decision boundary)"
        misclassified = pd.concat([misclassified, sample_border])

    # Sort by confidence descending (high-confidence errors first)
    misclassified = misclassified.sort_values("confidence", ascending=False).head(top_n)

    results = []
    for _, row in misclassified.iterrows():
        text = str(row["text"])
        true_d = str(row["department"])
        pred_d = str(row["predicted"])
        conf = float(row["confidence"])
        lang = str(row["language"])
        
        # Determine likely root cause
        diagnosis = "Ambiguous lexical overlap across department jurisdictions"
        t_lower = text.lower()
        for kw, diag in DIAGNOSIS_RULES:
            if kw in t_lower:
                diagnosis = diag
                break
        if len(text.split()) <= 4:
            diagnosis = "Sparse short query lacking sufficient contextual markers"
        elif row.get("diagnosis") and not pd.isna(row.get("diagnosis")):
            diagnosis = str(row["diagnosis"])

        if not diagnosis or pd.isna(diagnosis) or str(diagnosis).lower() == "nan":
            diagnosis = "Ambiguous lexical overlap across department jurisdictions"

        results.append({
            "id": str(row["id"]),
            "language": lang,
            "text": text,
            "true_department": true_d,
            "predicted_department": pred_d,
            "confidence": round(conf, 4),
            "likely_root_cause": diagnosis
        })

    return results
