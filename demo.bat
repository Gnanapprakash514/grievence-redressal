@echo off
echo ==========================================================
echo Starting Offline-Safe Multilingual Civic AI Demo (Windows)
echo ==========================================================

python -c "from src.data_generator import save_all_datasets; save_all_datasets()"
python -c "from src.generate_audio import generate_voice_waveforms; generate_voice_waveforms()"

echo Launching Streamlit dashboard...
start "" "http://localhost:8501"
streamlit run src/web/app.py --server.port 8501
pause
