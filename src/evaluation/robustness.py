"""Robustness stress testing: Typos, Code-mixing, ASR noise, and Short text."""
import random
import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.metrics import f1_score

def perturb_typos(text: str, rate: float = 0.15) -> str:
    """Randomly swaps or drops characters."""
    chars = list(text)
    n = len(chars)
    for i in range(n - 1):
        if random.random() < rate:
            # Swap adjacent
            chars[i], chars[i+1] = chars[i+1], chars[i]
    return "".join(chars)

def perturb_code_mixing(text: str) -> str:
    """Injects English municipal terms into Indic text to simulate code-mixing."""
    replacements = {
        "पानी": "water supply problem",
        "बिजली": "electricity cut issue",
        "सड़क": "damaged road pothole",
        "कचरा": "garbage waste",
        "மருத்துவமனை": "hospital emergency",
        "குடிநீர்": "drinking water pipeline",
        "విద్యుత్": "power breakdown",
        "డెంగ్యూ": "dengue epidemic",
        "জলের": "water problem",
        "গর্ত": "pothole road accident",
        "पाणी": "water shortage"
    }
    res = text
    for k, v in replacements.items():
        if k in res:
            res = res.replace(k, f"{k} ({v})")
    return res

def perturb_asr_noise(text: str, error_rate: float = 0.20) -> str:
    """Simulates ASR transcription errors (word deletions, insertions, acoustic slips)."""
    words = text.split()
    corrupted = []
    for w in words:
        r = random.random()
        if r < 0.08:
            continue  # Deletion
        elif r < 0.15:
            corrupted.append(w)
            corrupted.append("the")  # Acoustic insertion
        elif r < error_rate:
            # Phonetic slip: duplicate or drop last char
            corrupted.append(w[:-1] if len(w) > 3 else w)
        else:
            corrupted.append(w)
    return " ".join(corrupted) if corrupted else text

def perturb_short_text(text: str, max_words: int = 4) -> str:
    """Truncates complaint to first 3-4 words (ultra-short text)."""
    words = text.split()
    return " ".join(words[:max_words]) if len(words) > max_words else text

def evaluate_robustness_suite(model, df_test: pd.DataFrame, seed: int = 42) -> Dict[str, Dict]:
    """
    Evaluates macro-F1 across 4 synthetic corruption regimes:
    1. Clean baseline
    2. Typos
    3. Code-mixing
    4. ASR-noise
    5. Short text
    """
    random.seed(seed)
    y_true = df_test["department"].tolist()

    # 1. Clean
    clean_preds = model.predict(df_test)
    clean_f1 = f1_score(y_true, clean_preds, average="macro", zero_division=0)

    # 2. Typos
    df_typos = df_test.copy()
    df_typos["text"] = [perturb_typos(t) for t in df_test["text"]]
    typo_preds = model.predict(df_typos)
    typo_f1 = f1_score(y_true, typo_preds, average="macro", zero_division=0)

    # 3. Code-mixing
    df_cm = df_test.copy()
    df_cm["text"] = [perturb_code_mixing(t) for t in df_test["text"]]
    cm_preds = model.predict(df_cm)
    cm_f1 = f1_score(y_true, cm_preds, average="macro", zero_division=0)

    # 4. ASR noise
    df_asr = df_test.copy()
    df_asr["text"] = [perturb_asr_noise(t) for t in df_test["text"]]
    asr_preds = model.predict(df_asr)
    asr_f1 = f1_score(y_true, asr_preds, average="macro", zero_division=0)

    # 5. Short text
    df_short = df_test.copy()
    df_short["text"] = [perturb_short_text(t) for t in df_test["text"]]
    short_preds = model.predict(df_short)
    short_f1 = f1_score(y_true, short_preds, average="macro", zero_division=0)

    return {
        "clean": {"macro_f1": round(float(clean_f1), 4), "retention_pct": 100.0},
        "typos": {"macro_f1": round(float(typo_f1), 4), "retention_pct": round(float(typo_f1 / max(clean_f1, 1e-4) * 100), 2)},
        "code_mixing": {"macro_f1": round(float(cm_f1), 4), "retention_pct": round(float(cm_f1 / max(clean_f1, 1e-4) * 100), 2)},
        "asr_noise": {"macro_f1": round(float(asr_f1), 4), "retention_pct": round(float(asr_f1 / max(clean_f1, 1e-4) * 100), 2)},
        "short_text": {"macro_f1": round(float(short_f1), 4), "retention_pct": round(float(short_f1 / max(clean_f1, 1e-4) * 100), 2)}
    }
