"""Baseline models: TF-IDF + LinearSVC and Rule-based Priority."""
import re
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from src.config import DEPARTMENTS, PRIORITY_LEVELS, PRIORITY_ORDINAL
from src.preprocessing import URGENCY_KEYWORDS

class TfidfLinearSVCModel:
    """TF-IDF + LinearSVC baseline with probability calibration."""
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            analyzer="char_wb",
            max_features=10000,
            sublinear_tf=True
        )
        base_svc = LinearSVC(C=1.0, random_state=random_state, max_iter=2000)
        self.classifier = CalibratedClassifierCV(estimator=base_svc, cv=3)
        self.classes_ = np.array(DEPARTMENTS)

    def _extract_texts(self, texts):
        if isinstance(texts, pd.DataFrame):
            return texts["text"].tolist()
        elif hasattr(texts, "tolist"):
            return texts.tolist()
        return texts

    def fit(self, texts, labels):
        t_list = self._extract_texts(texts)
        if isinstance(labels, pd.DataFrame) or hasattr(labels, "tolist"):
            labels = labels.tolist() if hasattr(labels, "tolist") else labels
        X = self.vectorizer.fit_transform(t_list)
        self.classifier.fit(X, labels)
        self.classes_ = self.classifier.classes_
        return self

    def predict(self, texts) -> np.ndarray:
        t_list = self._extract_texts(texts)
        X = self.vectorizer.transform(t_list)
        return self.classifier.predict(X)

    def predict_proba(self, texts) -> np.ndarray:
        t_list = self._extract_texts(texts)
        X = self.vectorizer.transform(t_list)
        return self.classifier.predict_proba(X)

class RuleBasedPriorityModel:
    """Keyword & regex rule-based Priority classifier."""
    def __init__(self):
        self.classes_ = np.array(PRIORITY_LEVELS)

    def predict_one(self, text: str) -> str:
        t_lower = text.lower()
        
        # Critical keywords
        critical_cues = [
            "11kv", "chilling", "shock", "fire", "explosion", "dangling", "blast",
            "icú", "icu", "poison", "life danger", "चिंगारी", "आग", "धमाका", "करंट",
            "உயிருக்கு ஆபத்து", "தீ விபத்து", "தீப்பொறி", "ప్రాణాపాయం", "మంటలు",
            "বিপদ", "স্ফুিলঙ্গ", "विद्युतস্পৃষ্ট", "स्फोट", "ठिणग्या"
        ]
        for c in critical_cues:
            if c in t_lower:
                return "Critical"

        # High priority cues
        high_cues = [
            "hospital", "maternity", "burst", "cholera", "dengue", "overflowing",
            "rotting", "maggots", "attacked", "अस्पताल", "डेंगू", "पाइपलाइन फट",
            "மருத்துவமனை", "கொசுக்கள்", "సామూహిక", "রোগ", "साथीचा रोग"
        ]
        for h in high_cues:
            if h in t_lower:
                return "High"

        # Low priority cues
        low_cues = [
            "inquiry", "procedure", "application", "status", "pending", "form",
            "checklist", "सत्यापन", "आवेदन", "விண்ணப்பம்", "தகவல்", "దరఖాస్తు",
            "তথ্য", "माहिती", "अर्ज"
        ]
        for l in low_cues:
            if l in t_lower:
                return "Low"

        # Default to Medium
        return "Medium"

    def predict(self, texts: List[str]) -> np.ndarray:
        return np.array([self.predict_one(t) for t in texts])

    def predict_proba(self, texts: List[str]) -> np.ndarray:
        preds = self.predict(texts)
        probas = []
        for p in preds:
            row = [0.05, 0.05, 0.05, 0.05]
            idx = PRIORITY_ORDINAL[p]
            row[idx] = 0.85
            probas.append(row)
        return np.array(probas)
