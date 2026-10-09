"""Unit tests for language detection and urgency feature extraction."""
import pytest
from src.preprocessing import detect_language, extract_urgency_features, clean_text

def test_language_detection_all_languages():
    samples = {
        "en": "Water pipeline burst on fourth cross road",
        "hi": "पीने के पानी की मुख्य पाइपलाइन फट गई है",
        "ta": "குடிநீர் குழாய் உடைந்து கழிவுநீர் கலக்கிறது",
        "te": "తాగునీటి పైపు పగిలి మురుగునీరు కలుస్తోంది",
        "bn": "প্রধান পানীয় জলের পাইপ ফেটে নর্দমার নোংরা জল মিশছে",
        "mr": "मुख्य पिण्याच्या पाण्याची पाइपलाइन फुटून गटाराचे पाणी मिसळत आहे"
    }
    for expected_lang, text in samples.items():
        detected = detect_language(text)
        assert detected == expected_lang, f"Failed for {expected_lang}: got {detected}"

def test_urgency_features():
    texts = [
        "Routine property tax application inquiry",
        "High tension 11kV electrical wire snapped, sparks and explosion risk! Immediate danger!"
    ]
    feats = extract_urgency_features(texts)
    assert feats.shape == (2, 3)
    # First sample has no urgency
    assert feats[0][2] == 0.0
    # Second sample has urgency keywords and exclamation
    assert feats[1][2] == 1.0
    assert feats[1][0] >= 1.0

def test_clean_text():
    raw = "  Complaint  with   excessive   spaces \n and tabs  "
    cleaned = clean_text(raw)
    assert cleaned == "Complaint with excessive spaces and tabs"
