"""Preprocessing, language detection, urgency feature extraction, and text normalizers."""
import re
import numpy as np
from typing import Dict, List, Tuple

# Unicode range detection for Indian scripts
UNICODE_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari (Hindi/Marathi)
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
    "bn": (0x0980, 0x09FF),  # Bengali
}

URGENCY_KEYWORDS = {
    "en": ["danger", "urgent", "critical", "shock", "fire", "blast", "explosion", "spark", "life", "children", "icu", "emergency", "collapsed", "poison", "fatal", "outbreak"],
    "hi": ["खतरा", "आग", "धमाका", "चिंगारी", "करंट", "मौत", "बच्चे", "अस्पताल", "तुरंत", "आपातकाल", "जहरीला", "आईसीयू", "गंभीर", "मरीज"],
    "ta": ["ஆபத்து", "தீ", "வெடிப்பு", "மின்சாரம்", "தீப்பொறி", "குழந்தைகள்", "மருத்துவமனை", "அவசரம்", "உடனடி", "காயம்", "உயிருக்கு"],
    "te": ["ప్రమాదం", "మంటలు", "పేలుడు", "విద్యుత్", "షాక్", "పిల్లలు", "ఆసుపత్రి", "అత్యవసరం", "ఐసీయూ", "గాయాలు", "ప్రాణాపాయం"],
    "bn": ["বিপদ", "আগুন", "বিস্ফোরণ", "বিদ্যুৎ", "শক", "শিশু", "হাসপাতাল", "জরুরি", "বিষাক্ত", "কলেরা", "রক্তাক্ত"],
    "mr": ["धोका", "आग", "स्फोट", "करंट", "ठिणगी", "मुले", "दवाखाना", "तातडीने", "विषारी", "जखमी", "रुग्णालय"]
}

MARATHI_DISTINCTIVES = ["आहे", "आहेत", "झाला", "झाली", "केली", "नाही", "होते", "करावे", "प्रभाग", "घरपट्टी", "धुरळणी"]

def detect_language(text: str) -> str:
    """Detects text language with fast unicode script frequency and lexical marker heuristics."""
    if not text or not text.strip():
        return "en"
    
    counts = {"en": 0, "devanagari": 0, "ta": 0, "te": 0, "bn": 0}
    for char in text:
        cp = ord(char)
        if 0x0900 <= cp <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["ta"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["te"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["bn"] += 1
        elif 0x0041 <= cp <= 0x005A or 0x0061 <= cp <= 0x007A:
            counts["en"] += 1

    total_indic = counts["devanagari"] + counts["ta"] + counts["te"] + counts["bn"]
    if total_indic == 0:
        return "en"

    # Identify dominant Indic script
    best_script = max(["devanagari", "ta", "te", "bn"], key=lambda k: counts[k])
    
    if best_script == "devanagari":
        # Disambiguate Hindi vs Marathi
        for marker in MARATHI_DISTINCTIVES:
            if marker in text:
                return "mr"
        return "hi"
    
    return best_script

def extract_urgency_features(texts: List[str]) -> np.ndarray:
    """
    Extracts numerical urgency feature vectors:
    - Urgency keyword count
    - Exclamation / punctuation stress count
    - High-stakes keyword presence indicator
    """
    all_keywords = set()
    for kw_list in URGENCY_KEYWORDS.values():
        all_keywords.update(kw_list)

    features = []
    for text in texts:
        t_lower = text.lower()
        kw_hits = sum(1 for kw in all_keywords if kw in t_lower)
        exclamations = text.count("!") + text.count("?")
        has_urgency = 1.0 if (kw_hits > 0 or exclamations > 0) else 0.0
        features.append([float(kw_hits), float(exclamations), has_urgency])

    return np.array(features, dtype=np.float32)

def clean_text(text: str) -> str:
    """Standardizes whitespace, normalizes characters."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text).strip()
    return text
