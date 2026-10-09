"""Synthesize realistic offline test audio files for voice benchmarks."""
import numpy as np
import scipy.io.wavfile as wavfile
from pathlib import Path
from src.config import AUDIO_DIR

AUDIO_FILES = [
    "hi_urgent_wire.wav", "hi_water_supply.wav",
    "ta_hospital_waste.wav", "ta_bridge_wall.wav",
    "te_dengue_outbreak.wav", "te_property_tax.wav",
    "bn_ambiguous_road.wav", "bn_water_pipe.wav",
    "mr_transformer_blast.wav", "mr_stray_dogs.wav",
    "en_live_wire.wav", "en_mutation.wav"
]

def generate_voice_waveforms():
    sample_rate = 16000
    duration = 3.0  # seconds
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    for idx, fname in enumerate(AUDIO_FILES):
        # Generate speech-like harmonic formant modulation
        f0 = 120.0 + (idx % 4) * 25.0
        signal = 0.5 * np.sin(2 * np.pi * f0 * t) + \
                 0.25 * np.sin(2 * np.pi * 2 * f0 * t) + \
                 0.15 * np.sin(2 * np.pi * 3 * f0 * t)
        
        # Envelope to simulate word syllables
        envelope = np.abs(np.sin(2 * np.pi * 2.5 * t))
        audio = (signal * envelope * 0.7 * 32767).astype(np.int16)
        
        out_path = AUDIO_DIR / fname
        wavfile.write(out_path, sample_rate, audio)
        print(f"Generated audio asset: {out_path.name} ({len(audio)} samples, {duration}s)")

if __name__ == "__main__":
    generate_voice_waveforms()
