"""Unified end-to-end inference engine with step-by-step timings, routing, and explainability."""
import time
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd

from src.config import DEPARTMENTS, PRIORITY_LEVELS, REVIEW_CONFIDENCE_THRESHOLD, LANGUAGE_NAMES
from src.preprocessing import detect_language
from src.pipeline.asr import transcribe_audio_file
from src.pipeline.translation import translate_to_english
from src.pipeline.calibration import TemperatureScaler
from src.models.explainability import explain_prediction
from src.models.transformer import TransformerWrapper
from src.models.multitask import MultiTaskModelWrapper

class MultilingualRoutingPipeline:
    """End-to-end pipeline executing the 7-stage routing workflow."""
    def __init__(self, model_wrapper=None, priority_model=None, temperature_scaler: Optional[TemperatureScaler] = None):
        self.model = model_wrapper
        self.priority_model = priority_model
        self.scaler = temperature_scaler or TemperatureScaler()
        self.review_threshold = REVIEW_CONFIDENCE_THRESHOLD
        self._is_warmed_up = False

    def warmup(self):
        """Pre-heats models so first request is not delayed."""
        dummy_text = "Main water pipeline burst emergency"
        df_dummy = pd.DataFrame([{"text": dummy_text, "translated_text": dummy_text}])
        if self.model is not None:
            _ = self.model.predict_proba(df_dummy)
        if self.priority_model is not None:
            if hasattr(self.priority_model, "predict_priority"):
                _ = self.priority_model.predict_priority(df_dummy)
            elif hasattr(self.priority_model, "predict"):
                _ = self.priority_model.predict(df_dummy)
        self._is_warmed_up = True
        return self

    def process(self, text: Optional[str] = None, audio_path: Optional[Path] = None, language_override: Optional[str] = None) -> Dict[str, Any]:
        """
        Executes step-by-step pipeline with high-resolution latency tracking:
        1. Transcript -> 2. Language Detection -> 3. Translation ->
        4. Department -> 5. Priority -> 6. Word Attribution -> 7. Queue Routing
        """
        timings = {}
        t_start = time.perf_counter()

        # Step 1: Speech-to-Text / Input Acquisition
        t0 = time.perf_counter()
        if audio_path:
            transcript = transcribe_audio_file(audio_path)
        else:
            transcript = text.strip() if text else ""
        timings["asr_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        if not transcript:
            return {"error": "Empty complaint input received."}

        # Step 2: Language Auto-Detection
        t0 = time.perf_counter()
        detected_lang = language_override if language_override else detect_language(transcript)
        lang_name = LANGUAGE_NAMES.get(detected_lang, detected_lang.upper())
        timings["lang_detect_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 3: English Translation
        t0 = time.perf_counter()
        english_translation = translate_to_english(transcript, source_lang=detected_lang)
        timings["translation_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 4: Department Classification (with calibrated probabilities)
        t0 = time.perf_counter()
        df_in = pd.DataFrame([{"text": transcript, "translated_text": english_translation}])
        if self.model is not None:
            raw_probs = self.model.predict_proba(df_in)[0]
            cal_probs = self.scaler.scale_probs(raw_probs.reshape(1, -1))[0]
        else:
            cal_probs = np.ones(len(DEPARTMENTS)) / len(DEPARTMENTS)

        dept_idx = int(np.argmax(cal_probs))
        dept_pred = DEPARTMENTS[dept_idx]
        dept_conf = float(cal_probs[dept_idx])
        dept_distribution = {DEPARTMENTS[i]: round(float(cal_probs[i]), 4) for i in range(len(DEPARTMENTS))}
        timings["classification_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 5: Priority Prediction
        t0 = time.perf_counter()
        if hasattr(self.model, "predict_priority"):
            prio_pred = self.model.predict_priority(df_in)[0]
        elif self.priority_model is not None:
            prio_pred = self.priority_model.predict(df_in)[0]
        else:
            prio_pred = "Medium"
        timings["priority_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 6: Explainability & Word Attribution
        t0 = time.perf_counter()
        if self.model is not None:
            explanation = explain_prediction(
                text=transcript,
                predict_proba_fn=self.model.predict_proba,
                classes=DEPARTMENTS
            )
        else:
            explanation = {"top_words": [], "highlighted_html": transcript}
        timings["explainability_ms"] = round((time.perf_counter() - t0) * 1000, 2)

        # Step 7: Queue Routing & Selective Prediction Review Verdict
        needs_human_review = bool(dept_conf < self.review_threshold)
        if needs_human_review:
            review_verdict = "Needs human review"
            target_queue = "⚠️ Human Review Queue (Low Confidence / Ambiguous)"
        else:
            review_verdict = "Auto-routed"
            target_queue = f"Queue: {dept_pred} [Priority: {prio_pred}]"

        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        timings["total_ms"] = total_ms

        return {
            "transcript": transcript,
            "detected_language": detected_lang,
            "language_name": lang_name,
            "english_translation": english_translation,
            "department": dept_pred,
            "confidence": round(dept_conf, 4),
            "department_probabilities": dept_distribution,
            "priority": prio_pred,
            "top_words": explanation.get("top_words", []),
            "highlighted_html": explanation.get("highlighted_html", transcript),
            "review_verdict": review_verdict,
            "needs_human_review": needs_human_review,
            "target_queue": target_queue,
            "timings_ms": timings
        }
