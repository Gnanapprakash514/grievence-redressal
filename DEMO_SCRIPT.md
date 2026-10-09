# 5-Minute Judge Demonstration Script & Walkthrough

This script provides an exact, step-by-step walkthrough for demonstrating the **Multilingual Complaint Classification & Routing AI**.

---

## ⏱️ Walkthrough Timeline

### **[00:00 - 00:45] Overview & Motivation**
- **Speaker**: *"Distinguished judges, in large Indian municipalities, citizen grievances arrive across multiple languages—Hindi, Tamil, Telugu, Bengali, Marathi, and English—often mixed with colloquial phrasing or transcribed through noisy voice calls. Routing them manually takes hours, while critical hazards like dangling 11kV power wires or cholera outbreaks get buried. Our system performs automated, calibrated, multi-task grievance triage in under 15 milliseconds on CPU with strict human-in-the-loop safeguards."*
- **Action**: Show home dashboard header with 6 supported languages and model indicators.

---

### **[00:45 - 01:45] Demo 1: High-Urgency Code-Mixed Hazard (Live Playground)**
- **Action**: Navigate to `🎮 Live Playground`.
- **Input Text**:
  ```text
  Main road pe 11kV electrical wire snap ho gaya hai aur sparks nikal rahe hain, children park ke pass! Extreme danger!
  ```
- **Click**: `🚀 Submit & Route`.
- **Expected Outputs**:
  1. **Detected Language**: Hindi (`hi`) [Latin/Devanagari code-mixed] (~0.3 ms)
  2. **Translation**: High tension 11kV electrical wire snapped and sparks erupting near park
  3. **Department**: `Electricity & Power` with **>95% Confidence**
  4. **Priority**: `⚡ Critical Priority` (Red badge)
  5. **Explainability**: Highlighted driving tokens: `11kV`, `sparks`, `danger`, `wire`
  6. **Routing Queue**: `Electricity & Power Queue [Priority: Critical]`

---

### **[00:45 - 02:30] Demo 2: Regional Voice Grievance & Pre-Recorded Audio**
- **Action**: In `🎮 Live Playground`, select Pre-recorded Audio Clip: `ta_hospital_waste.wav` (Tamil).
- **Click**: `🚀 Submit & Route`.
- **Expected Outputs**:
  1. **Transcript**: `மருத்துவமனை வாசலில் குப்பைகள் அழுகி புழுக்கள் நெளிகின்றன...`
  2. **Detected Language**: Tamil (`ta`)
  3. **Department**: `Sanitation & Solid Waste`
  4. **Priority**: `Critical Priority`
  5. **Explainability**: Identifies `மருத்துவமனை` (hospital) and `குப்பைகள்` (garbage) as primary causal drivers.

---

### **[02:30 - 03:15] Demo 3: Selective Prediction & Human-in-the-Loop Moment**
- **Speaker**: *"A critical AI safety requirement is knowing when NOT to make an automated decision. Notice this ambiguous complaint."*
- **Action**: Navigate to `📋 Curated Demo Cases`, expand **Case 7 (Bengali Ambiguous Case)**, and click `▶️ Load Case 7`.
- **Input Text**:
  ```text
  রাস্তার ধারের অবস্থা খুব খারাপ, সবাই ভোগান্তিতে আছে, অবিলম্বে পরিদর্শন করুন।
  ```
- **Expected Outputs**:
  - **Department Confidence**: `< 0.72` (Below Review Threshold $\tau=0.72$).
  - **Verdict**: ⚠️ **`NEEDS HUMAN REVIEW`** banner appears in red.
  - **Routing Queue**: `⚠️ Human Review Queue (Low Confidence / Ambiguous)`.
- **Human-in-the-Loop Correction**:
  - Under **Human-in-the-Loop Feedback & Audit**, select Correct Department: `Roads & Public Infrastructure`.
  - Click `💾 Save Correction`.
  - Watch the **"Human Feedback Corrections"** counter in the sidebar increment immediately!

---

### **[03:15 - 04:00] Demo 4: High-Throughput Live Stream Simulation**
- **Speaker**: *"Now let's see how the triage engine handles a high-velocity municipal surge."*
- **Action**: Navigate to `⚡ Live Stream Simulation (50)` tab.
- **Click**: `▶️ Replay 50 Complaints`.
- **Observe**:
  - Feed replays 50 test complaints at ~5 complaints per second.
  - Real-time counters increment dynamically: Total Ingested (50/50), Critical Alerts, Review Defers.
  - Live table fills with auto-routed queues and execution latencies.

---

### **[04:00 - 05:00] Demo 5: Judge Room — Model Performance & Rigor**
- **Action**: Navigate to `📊 Model Performance & Metrics` tab.
- **Key Points to Highlight to Judges**:
  1. **Real Runs & Reproducibility**: Point out that every number is read directly from `reports/*.json` and logs to MLflow.
  2. **Model Comparison**: Show bar chart with error bars across 3 seeds (MuRIL achieves highest macro-F1).
  3. **Statistical Significance**: Point to the **Paired Bootstrap test (1,000 resamples)** confirming $p < 0.05$ superiority.
  4. **Reliability & ECE**: Show Reliability Diagram displaying ECE reduction via Temperature Scaling.
  5. **Accuracy-vs-Coverage Curve**: Demonstrate that setting $\tau=0.72$ guarantees >95% accuracy on auto-routed complaints.
  6. **Latency**: Show CPU latency bar chart demonstrating sub-15ms inference.
- **Concluding Action**: Click `📥 Download Full Evaluation Report (Markdown)` to demonstrate audit-ready artifact export.
