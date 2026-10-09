"""Unit tests for the end-to-end Multilingual Routing Pipeline."""
import pytest
from pathlib import Path
from src.pipeline.engine import MultilingualRoutingPipeline
from src.pipeline.asr import compute_wer, transcribe_audio_file
from src.pipeline.translation import translate_to_english
from src.config import AUDIO_DIR, GOLD_DIR

def test_wer_computation():
    ref = "drinking water pipeline burst"
    hyp_identical = "drinking water pipeline burst"
    assert compute_wer(ref, hyp_identical) == 0.0

    hyp_one_sub = "drinking sewer pipeline burst"
    assert compute_wer(ref, hyp_one_sub) == 0.25

def test_translation_engine():
    hi_text = "पीने के पानी की मुख्य पाइपलाइन फट गई"
    en_out = translate_to_english(hi_text, source_lang="hi")
    assert "drinking water pipeline" in en_out.lower()

def test_end_to_end_pipeline_execution():
    from src.models.baselines import TfidfLinearSVCModel, RuleBasedPriorityModel
    import pandas as pd

    # Quick dummy models
    texts = [
        "drinking water pipe burst",
        "power cut 11kV live wire spark",
        "pothole on bridge accident",
        "garbage pile rotting in street",
        "dengue fever outbreak hospital",
        "property tax receipt demand notice"
    ]
    depts = [
        "Water Supply & Sewage",
        "Electricity & Power",
        "Roads & Public Infrastructure",
        "Sanitation & Solid Waste",
        "Public Health & Vector Control",
        "Revenue & Municipal Administration"
    ]
    texts = texts * 3
    depts = depts * 3
    model = TfidfLinearSVCModel(random_state=42).fit(texts, depts)
    prio_model = RuleBasedPriorityModel()

    pipeline = MultilingualRoutingPipeline(model_wrapper=model, priority_model=prio_model)
    res = pipeline.process(text="Main road 11kV electrical wire snapped and spark emergency!")

    # Verify all 7 steps present
    assert "transcript" in res
    assert "detected_language" in res
    assert "english_translation" in res
    assert "department" in res
    assert "confidence" in res
    assert "priority" in res
    assert "top_words" in res
    assert "highlighted_html" in res
    assert "review_verdict" in res
    assert "timings_ms" in res
    assert res["timings_ms"]["total_ms"] > 0
