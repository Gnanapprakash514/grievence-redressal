# 🛡️ Fail-Safe Production & Demo Checklist

Ensure all items are verified before presenting to the judging panel.

---

## 1. Pre-Flight Model & Artifact Verification
- [x] **Model Weights Cached Locally**:
  - `artifacts/models/best_muril_model.pt` exists and readable.
  - `artifacts/models/multitask_model.pt` exists and readable.
  - `artifacts/models/pipeline_config.json` calibrated with temperature and review threshold $\tau=0.72$.
- [x] **Evaluation Reports Generated**:
  - All 11 JSON files present in `reports/` (`experiments.json`, `department_metrics.json`, `priority_metrics.json`, etc.).
  - All 7 PNG figures rendered in `reports/figures/`.
  - `reports/experiments.md` compiled with 3-seed comparison table.
- [x] **Experiment Tracking Active**:
  - `mlruns.db` SQLite database initialized and populated with all runs, parameters, metrics, and curves.

---

## 2. Audio & Speech Fallback Readiness
- [x] **12 Pre-Recorded Audio Files Generated**:
  - `data/audio/hi_urgent_wire.wav`, `data/audio/hi_water_supply.wav`
  - `data/audio/ta_hospital_waste.wav`, `data/audio/ta_bridge_wall.wav`
  - `data/audio/te_dengue_outbreak.wav`, `data/audio/te_property_tax.wav`
  - `data/audio/bn_ambiguous_road.wav`, `data/audio/bn_water_pipe.wav`
  - `data/audio/mr_transformer_blast.wav`, `data/audio/mr_stray_dogs.wav`
  - `data/audio/en_live_wire.wav`, `data/audio/en_mutation.wav`
- [x] **Microphone Fallback Mechanism**:
  - If live browser microphone permissions fail or ambient noise is high, immediately select the corresponding pre-recorded `.wav` file from the dropdown.

---

## 3. Database & Simulation Seed Integrity
- [x] **Corpus Integrity**:
  - 1,500 balanced multilingual complaints present in `data/processed/complaints_all.csv`.
- [x] **Curated Demo Pool**:
  - 12 curated test complaints in `data/gold_reference/curated_demo_cases.json`.
- [x] **Live Stream Replay Pool**:
  - 50 test complaints in `data/gold_reference/stream_simulation_50.json`.
- [x] **Human Feedback Table**:
  - `artifacts/feedback.json` initialized and writable by application process.

---

## 4. Offline & Networking Safety
- [x] **Zero Cloud / Internet Dependencies**:
  - System operates in 100% air-gapped / offline environment.
  - Tokenizers, embeddings, and inference execute entirely in local PyTorch runtime on CPU.
- [x] **Container Port Verification**:
  - Default UI binds to `http://localhost:8501`.
  - Verify port 8501 is not occupied before launching (`netstat -ano | findstr 8501`).

---

## 5. Rapid Recovery Commands
- **Launch Demo (Windows)**:
  ```powershell
  .\demo.bat
  ```
- **Launch Demo (Linux / Mac)**:
  ```bash
  chmod +x demo.sh && ./demo.sh
  ```
- **Launch via Docker**:
  ```bash
  docker compose up --build
  ```
- **Full Retrain & Regenerate Reports from Scratch**:
  ```powershell
  python reproduce.py
  # or
  make reproduce
  ```
