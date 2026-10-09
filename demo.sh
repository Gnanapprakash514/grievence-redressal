#!/usr/bin/env bash
set -e

echo "=========================================================="
echo "Starting Offline-Safe Multilingual Civic AI Demo"
echo "=========================================================="

# Ensure models & data are ready
python -c "from src.data_generator import save_all_datasets; save_all_datasets()"
python -c "from src.generate_audio import generate_voice_waveforms; generate_voice_waveforms()"

echo "Pre-warming models and launching Streamlit web dashboard..."
streamlit run src/web/app.py --server.port 8501 --server.headless false
