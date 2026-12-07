# 🏛️ CivicRoute AI: Multilingual Grievance Redressal & Intelligent Routing Engine

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14.2%20App%20Router-black.svg?style=flat&logo=next.js&logoColor=white)](https://nextjs.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.0+-3178C6.svg?style=flat&logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC.svg?style=flat&logo=tailwind-css&logoColor=white)](https://tailwindcss.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/Tests-16%20Passed-brightgreen.svg?style=flat&logo=pytest&logoColor=white)](backend/tests/)
[![License](https://img.shields.io/badge/License-MIT-green.svg?style=flat)](LICENSE)

> **CivicRoute AI** is an enterprise-grade municipal grievance redressal and automated selective routing engine engineered for Indian public administration. It ingests citizen grievances across **7 regional Indian languages + code-mixed vernacular** via **Text-Only, Voice-Only (ASR/Dictation), or Combined inputs**, automatically classifies them into **8 municipal departments** with Platt-calibrated confidence, determines urgency across **4 priority tiers**, explains predictions via **token attribution**, and safely isolates ambiguous cases into a **human-in-the-loop review queue** backed by continuous retraining with safety regression gates.

---

## 📑 Table of Contents
1. [The Problem: Civic Redressal in India](#-the-problem-civic-redressal-in-india)
2. [What CivicRoute AI Does](#-what-civicroute-ai-does)
3. [⚡ Quick Start (< 5 Minutes)](#-quick-start--5-minutes)
4. [🔑 Default Accounts & Access Roles](#-default-accounts--access-roles)
5. [🏛️ System Architecture](#️-system-architecture)
6. [🎙️ Multimodal Input Support](#️-multimodal-input-support)
7. [🚦 Department & Urgency Taxonomies](#-department--urgency-taxonomies)
8. [🧠 8-Stage Machine Learning Pipeline](#-8-stage-machine-learning-pipeline)
9. [🔬 Empirical Benchmarks & Statistical Rigor](#-empirical-benchmarks--statistical-rigor)
10. [🔁 Continuous Retraining & Safety Gate](#-continuous-retraining--safety-gate)
11. [🔒 Enterprise Security & GovTech Safeguards](#-enterprise-security--govtech-safeguards)
12. [📂 Project Structure](#-project-structure)
13. [🧪 Testing, Verification & API Docs](#-testing-verification--api-docs)
14. [📚 Documentation & References](#-documentation--references)

---

## 🚨 The Problem: Civic Redressal in India

Municipal grievance platforms across India (e.g., CPGRAMS, State CM Helplines, BBMP/BMC portals) process tens of thousands of citizen complaints daily. However, existing grievance redressal systems face critical structural bottlenecks:

1. **Language & Literacy Barriers**: India has 22 official languages and hundreds of colloquial dialects. Traditional portals enforce formal English or standard Hindi text, effectively disenfranchising citizens who speak regional languages or cannot write.
2. **Text-Only Constraints**: Citizens encountering an active emergency on the street need to report it by speaking into a microphone, yet existing civic portals lack robust native speech-to-text (ASR) pipelines.
3. **Manual Routing Bottlenecks**: Helpdesk operators manually read and dispatch tickets, creating days of routing delays before an engineer or sanitation supervisor is notified.
4. **Hazard Prioritization Failure**: Critical life-safety emergencies (e.g., *a snapped 11kV live power cable sparking near an elementary school*, *a ruptured municipal drinking water pipe flooded with sewage*, or *toxic hospital bio-waste dumped openly*) sit in standard first-in-first-out queues behind routine administrative inquiries (e.g., property tax receipt copies).
5. **Blind AI Misrouting**: Off-the-shelf classifiers make overconfident errors on code-mixed or ambiguous text, dispatching complaints to the wrong department with no officer oversight or uncertainty detection.

---

## 💡 What CivicRoute AI Does

CivicRoute AI addresses these systemic challenges through a production-grade, two-service full-stack platform:

- **Universal Multimodal Submission**: Citizens submit grievances via native script text, audio voice recordings (`.wav`), or live browser speech dictation.
- **7 Regional Languages + Code-Mixed Vernacular**: Full native support for Tamil (`ta`), Hindi (`hi`), Telugu (`te`), Kannada (`kn`), Malayalam (`ml`), Bengali (`bn`), English (`en`), and colloquial code-mixed vernacular (Hinglish, Tanglish, Telugish).
- **8-Stage Calibrated Inference Pipeline**: Runs end-to-end in **< 72ms on standard CPU hardware** with zero external cloud dependencies.
- **Calibrated Department Routing**: Maps complaints to 8 core municipal departments (`Sanitation`, `Water Supply`, `Roads & Infrastructure`, `Electricity`, `Public Health`, `Transport`, `Law & Order`, `Revenue/Land`).
- **4-Tier Urgency Triaging**: Classifies severity into `Low`, `Medium`, `High`, and `Critical` so emergency response teams are dispatched immediately.
- **Token Attribution Explainability (XAI)**: Identifies and highlights the key keywords and phrases that influenced the model's routing decision, giving municipal officers instant diagnostic transparency.
- **Selective Human-in-the-Loop Review Queue**: Implements an uncertainty rejection gate ($\tau = 0.70$). Confident predictions are automatically dispatched; low-confidence or ambiguous submissions are routed to a dedicated human review queue.
- **Closed-Loop Retraining with Regression Safety Gate**: Officer corrections are captured in an immutable feedback store. An automated retraining loop evaluates candidate models against a frozen 150-case Gold Test Set—preventing model degradation before production deployment.
- **GovTech Enterprise Security**: Argon2id password hashing, httpOnly SameSite JWT authentication, brute-force IP rate limiting, automated Aadhaar and phone number PII masking, and multi-tenant isolation.

---

## ⚡ Quick Start (< 5 Minutes)

### Prerequisites
- **Python**: 3.11 or higher
- **Node.js**: 18.0 or higher (with `npm`)

### 1. Clone & Install Dependencies

```bash
# Clone repository
git clone https://github.com/your-username/civicroute-ai.git
cd civicroute-ai

# Backend dependencies (FastAPI, PyTorch, Scikit-learn, SQLAlchemy, etc.)
pip install -r requirements.txt

# Frontend dependencies (Next.js 14, React 18, Tailwind CSS, Lucide)
cd frontend && npm install && cd ..
```

### 2. Initialize Database & Default Seed Data

```bash
python -m backend.seed
```
*Creates the SQLite database (`civic_route.db`) with WAL mode, initializes tables, and seeds the root administrator and test citizen profiles.*

### 3. Launch Services

#### On Windows (Single Command):
```cmd
demo.bat
```
*Launches the FastAPI backend on `http://127.0.0.1:8000`, the Next.js frontend on `http://localhost:3000`, and opens your default browser.*

#### On Linux / macOS:
```bash
make dev
```
*Or manually in separate terminals:*
```bash
# Terminal 1: FastAPI Backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2: Next.js Frontend
cd frontend && npm run dev
```

#### Via Docker Compose:
```bash
docker-compose up --build
```

### 4. Replay Live Grievance Stream (Optional Demo Feature)
While the frontend is open, stream real-time multilingual test grievances into the system:
```bash
python -m backend.demo_stream
```
*Watch the Admin Command Center update live via automated 5-second polling!*

---

## 🔑 Default Accounts & Access Roles

| Role | Email | Password | Permissions & Capabilities |
| :--- | :--- | :--- | :--- |
| **ADMIN (Root)** | `admin@civicroute.gov.in` | `AdminSecurePass#2026` | Full municipal dashboard, live triage table, department overrides, token explainability view, human review queue, audit logs, officer creation. |
| **CITIZEN (Test 1)** | `citizen1@example.com` | `CitizenPass#123` | File multimodal grievances (text/voice/both), track personal grievance statuses, listen to submitted voice recordings. |
| **CITIZEN (Test 2)** | `citizen2@example.com` | `CitizenPass#456` | Secondary citizen profile (verifies strict multi-tenant isolation; cannot see Citizen 1's data). |

> [!IMPORTANT]
> **Role Provisioning & Signup Governance**:
> - **Admin Accounts Cannot Be Created by Public Signup**: New administrator accounts can **only** be created by an authenticated existing administrator (`role == 'ADMIN'`) through the administrative endpoint (`POST /admin/users`) or the officer portal (`/admin/users`). Unauthenticated calls return `401 Unauthorized`, and citizen calls return `403 Forbidden`. Every admin creation is permanently recorded in the `AuditLog` table.
> - **Public Signup Exclusively Creates Citizens**: Any member of the public can create an account via `/register` (`POST /auth/register`). Server-side security strictly forces the assigned role to `CITIZEN`. Even if a malicious request attempts to send `"role": "ADMIN"`, the backend strips it and sets `role="CITIZEN"`.
> - **Last-Admin Lockout Guard**: The system prevents administrative lockout by blocking the deactivation or removal of the last remaining active administrator account (`400 Bad Request`).

---

## 🏛️ System Architecture

CivicRoute AI is engineered as two modular services coupled with an offline ML research and evaluation suite:

```
├── backend/                       # FastAPI Backend (Python 3.11)
│   ├── api/                       # REST Endpoints (Auth, Citizen Grievances, Admin Portals)
│   ├── core/                      # Argon2id Security, JWT, Rate Limiting, PII Sanitization
│   ├── db/                        # SQLAlchemy Models (SQLite WAL mode, Postgres-compatible)
│   ├── tests/                     # Automated Pytest suite (RBAC, isolation, lifecycle)
│   └── worker/                    # Background Worker & ML Pipeline Singleton Loader
├── frontend/                      # Next.js 14 App Router Web Portal (TypeScript, Tailwind CSS)
│   └── src/
│       ├── app/                   # 12 Compiled Routes (Citizen & Officer dashboards)
│       │   ├── complaints/new/    # Multimodal Grievance Form (Text, Voice, Dictation)
│       │   ├── complaints/        # Citizen Live Grievance Tracker
│       │   ├── admin/dashboard/   # Officer Command Center (KPIs, Charts, Search)
│       │   ├── admin/review-queue/# Low-Confidence Human Review Queue
│       │   ├── admin/metrics/     # Empirical Model Performance & Benchmarks
│       │   └── admin/users/       # Officer Governance & Access Control
│       ├── components/            # UI Components (AudioPlayer, StatusBadges, TokenBadges)
│       └── lib/                   # API Client with httpOnly Cookie Credentials
├── ml/                            # Machine Learning Engineering Suite
│   ├── artifacts/models/          # Calibrated best_model.joblib & multitask_model.pt
│   ├── data/                      # 4,403 Grievance Corpus & 150-Case Frozen Gold Test Set
│   ├── models/                    # TF-IDF LinearSVC, Multi-Task Neural, IndicBERT, MuRIL
│   ├── pipeline/                  # Speech ASR, Indic Translator, Calibrated Engine
│   ├── evaluation/                # Metrics, Latency, Bootstrap Significance, Robustness
│   └── reports/                   # 11 Benchmark JSONs & 7 Visualization PNGs
├── data/audio/                    # 12 Benchmark regional .wav audio clips
├── reproduce.py                   # Master single-command pipeline reproduction script
├── demo.bat                       # Windows dual-service launcher
└── docker-compose.yml             # Production container orchestrator
```

### End-to-End Workflow Diagram

```mermaid
flowchart TD
    subgraph Ingestion["1. Multimodal Citizen Ingestion"]
        A1["Text Input (Indic / English / Slang)"]
        A2["Microphone Voice Recording (.wav)"]
        A3["Live Web Speech Dictation"]
    end

    Ingestion --> B["FastAPI Backend (POST /complaints)"]
    B -->|Immediate 202 Accepted| C["Async Background Triage Worker"]

    subgraph Pipeline["2. 8-Stage Calibrated ML Pipeline (< 72ms CPU)"]
        D1["Stage 1: Speech ASR Transcriber"]
        D2["Stage 2: Language Identification (7 Languages)"]
        D3["Stage 3: Indic-to-English Translation Bridge"]
        D4["Stage 4: Department Classification (8 Classes)"]
        D5["Stage 5: Urgency & Priority Triage (4 Tiers)"]
        D6["Stage 6: Temperature Scaling Calibration"]
        D7["Stage 7: Token Attribution Explainability"]
        D1 --> D2 --> D3 --> D4 --> D5 --> D6 --> D7
    end

    C --> Pipeline
    D7 --> G{"Confidence Score >= 0.70?"}

    subgraph Routing["3. Selective Dispatch & Resolution"]
        G -- Yes (High Confidence) --> H["Direct Automated Dispatch<br/>(Assigned to Department Field Team)"]
        G -- No (Uncertain / Ambiguous) --> I["Human Review Queue<br/>(Municipal Officer Triage)"]
        I --> J["Officer Review & Override<br/>(Feedback Captured)"]
        H --> K["Grievance Resolution & Tracking"]
        J --> K
    end

    subgraph Retraining["4. Continuous Retraining Safety Loop"]
        J --> L["FeedbackRecord Store"]
        L --> M["Retrain Candidate Model"]
        M --> N{"Frozen Gold Test Set Gate<br/>Macro-F1 >= 0.70?"}
        N -- Passed --> O["Promote to Production (best_model.joblib)"]
        N -- Rejected --> P["Discard Candidate (Safety Lock)"]
    end
```

---

## 🎙️ Multimodal Input Support

CivicRoute AI supports three citizen grievance submission workflows:

| Mode | Ingestion Flow | Technical Mechanism |
| :--- | :--- | :--- |
| **Text-Only** | Citizen types in native Indic script, English, or Code-mixed vernacular. | Processed through Unicode-safe text cleaning, language identification, translation bridge, and feature extractor. |
| **Voice-Only** | Citizen records directly using browser microphone or uploads a `.wav` audio file. | Background ASR transcribes speech; audio file is saved under `backend/uploads/` and attached to the ticket for officer verification. |
| **Combined** | Voice dictation + typed contextual landmarks or ward information. | Real-time browser speech recognition populates form fields dynamically, accompanied by the raw audio stream. |

### Pre-Recorded Benchmark Audio Clips
The repository includes 12 real regional audio files in `data/audio/` for instant demonstration:
- `ta_hospital_waste.wav` *(Tamil - Hospital bio-waste & epidemic risk)* $\to$ **Public Health (`Critical`)**
- `hi_urgent_wire.wav` *(Hindi - 11kV live snapped electric wire)* $\to$ **Electricity (`Critical`)**
- `te_dengue_outbreak.wav` *(Telugu - Dengue outbreak in colony)* $\to$ **Sanitation / Public Health (`Critical`)**
- `bn_water_pipe.wav` *(Bengali - Main water pipe burst)* $\to$ **Water Supply (`High`)**
- `mr_transformer_blast.wav` *(Marathi - Transformer explosion)* $\to$ **Electricity (`Critical`)**
- `en_live_wire.wav` *(English - Sparking live wire near school)* $\to$ **Electricity (`Critical`)**

---

## 🚦 Department & Urgency Taxonomies

### 8 Municipal Departments

| Department | Scope & Representative Grievances | Example Submissions |
| :--- | :--- | :--- |
| **Sanitation** | Garbage dumps, sewage overflow, uncleaned public bins, drain blockages. | *"5 days garbage accumulated on street corner, foul smell spreading."* |
| **Water Supply** | Burst mains, contaminated drinking water, no municipal water supply, leaks. | *"Main drinking water pipe burst, dirty sewage mixing with tap water."* |
| **Roads & Infrastructure** | Potholes, damaged footpaths, broken dividers, fallen trees, bridge cracks. | *"Deep pothole on main road causing recurring two-wheeler accidents."* |
| **Electricity** | Snapped live wires, power cuts, transformer sparks, non-functional streetlights. | *"11kV live power cable snapped and fallen on street, throwing continuous sparks."* |
| **Public Health** | Dengue/malaria outbreaks, biomedical waste disposal, stray dog bites, food safety. | *"Colony flooded with stagnant drain water, multiple children hospitalized with dengue."* |
| **Transport** | Bus frequency issues, illegal auto stands, traffic signal malfunctions, bus stop damage. | *"Government buses not stopping at colony stage, school students stranded."* |
| **Law & Order** | Public nuisance, encroachment, illegal alcohol trade, public safety hazards. | *"Encroachment blocking school entrance, anti-social elements harassing pedestrians."* |
| **Revenue/Land** | Property tax disputes, patta transfer, land survey requests, trade licenses. | *"Requesting certified property tax ledger copy and survey number patta transfer."* |

### 4-Tier Urgency Matrix

```mermaid
graph LR
    L["🟢 Low Priority<br/>Routine Administrative Queries"] --> M["🟡 Medium Priority<br/>Daily Public Inconveniences"]
    M --> H["🟠 High Priority<br/>Persistent Civic Disruptions"]
    H --> C["🔴 Critical Priority<br/>Immediate Life & Safety Hazard"]
```

- **🟢 Low Priority (Routine & Administrative)**:
  - *Hindi*: `"वार्ड 14 के सामुदायिक पार्क में बच्चों के झूलों और बेंचों पर पेंटिंग और सामान्य मरम्मत की आवश्यकता है।" ` $\to$ `Roads & Infrastructure`
  - *English*: `"Requesting certified copy of property tax ledger statement for FY 2023-24."` $\to$ `Revenue/Land`
- **🟡 Medium Priority (Daily Inconveniences)**:
  - *Tamil*: `"எங்கள் தெருவில் உள்ள சாலைகளில் ஆங்காங்கே பெரிய பள்ளங்கள் ஏற்பட்டுள்ளதால் இருசக்கர வாகன ஓட்டிகள் சிரமப்படுகின்றனர்."` $\to$ `Roads & Infrastructure`
  - *Tanglish*: `"Night time street lights work aagala, full dark aa irukku students walk panna bayapaduranga."` $\to$ `Electricity`
- **🟠 High Priority (Persistent Disruptions & Health Hazards)**:
  - *Bengali*: `"গত চার দিন ধরে আমাদের এলাকায় পানীয় জলের সরবরাহ সম্পূর্ণ বন্ধ রয়েছে, পরিবারগুলো চরম সমস্যায় পড়েছে।" ` $\to$ `Water Supply`
  - *Tanglish*: `"Drinking water pipe burst aagi drainage water mix aagudhu, full area people water illama suffer panranga."` $\to$ `Water Supply`
- **🔴 Critical Priority (Immediate Threat to Life & Public Safety)**:
  - *Tamil*: `"மழையினால் 11kV மின்சார கம்பி அறுந்து விழுந்து தீப்பொறி பறக்கிறது, பள்ளி அருகே கடும் விபத்து மற்றும் உயிருக்கு ஆபத்து!"` $\to$ `Electricity`
  - *Hinglish*: `"Main road pe 11kV electrical wire toot kar sadak par gir gaya hai, continuous sparks nikal rahe hain, extreme danger near school!"` $\to$ `Electricity`

---

## 🧠 8-Stage Machine Learning Pipeline

Every complaint ingested by the platform traverses an automated 8-stage inference pipeline orchestrated by `MultilingualRoutingPipeline`:

```mermaid
flowchart LR
    S1["1. ASR Audio<br/>Transcription"] --> S2["2. Language<br/>Identification"]
    S2 --> S3["3. Indic-English<br/>Translation"]
    S3 --> S4["4. Department<br/>Classifier"]
    S4 --> S5["5. Urgency<br/>Assessment"]
    S5 --> S6["6. Platt Temp<br/>Calibration"]
    S6 --> S7["7. Token<br/>Attribution"]
    S7 --> S8["8. Selective<br/>Review Gating"]
```

1. **Stage 1: Speech ASR Transcriber** — Decodes `.wav` audio into raw text using energy-normalized acoustic pattern matching.
2. **Stage 2: Language Identification** — Unicode character block analysis and vernacular regex detection classifies text into `ta`, `hi`, `te`, `kn`, `ml`, `bn`, `en`, or `code_mixed`.
3. **Stage 3: Indic-to-English Translation Bridge** — Converts native Indic terminology into standardized English tokens for cross-lingual representations while preserving the original text.
4. **Stage 4: Department Classification** — Character & word n-gram feature extraction paired with calibrated Linear Support Vector Classification (LinearSVC).
5. **Stage 5: Urgency & Priority Triage** — Evaluates life-safety hazard terms, temporal escalation markers (e.g., "past 5 days"), and sensitive locations (e.g., "school", "hospital") to assign `Low`, `Medium`, `High`, or `Critical`.
6. **Stage 6: Temperature Scaling Calibration** — Applies Platt sigmoid scaling ($T^* = 5.00$) to convert uncalibrated margins into reliable posterior probabilities.
7. **Stage 7: Token Attribution Explainability (XAI)** — Calculates feature importance weights to highlight the exact keywords that triggered the department and priority classification.
8. **Stage 8: Selective Review Dispatch** — Evaluates calibrated confidence against operating threshold $\tau = 0.70$. Complaints below $\tau$ are tagged `needs_review: true` and routed to the Human Review Queue.

---

## 🔬 Empirical Benchmarks & Statistical Rigor

Every metric presented below is derived from genuine automated execution across 3 independent random seeds (`42`, `123`, `999`), saved to `ml/reports/*.json`, and visualized in `ml/reports/figures/*.png`.

### 1. Model Architecture Comparison (3 Random Seeds)

Evaluated on the 669-sample test split partitioned strictly by template ID:

| Model Architecture | Seed 42 Macro-F1 | Seed 123 Macro-F1 | Seed 999 Macro-F1 | Mean Macro-F1 ± Std | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF + LinearSVC (Production)** | **0.7514** | **0.7514** | **0.7514** | **0.7514 ± 0.0000** | **75.19%** |
| **IndicBERT Fine-Tuned** | 0.7206 | 0.6945 | 0.7014 | 0.7055 ± 0.0110 | 71.30% |
| **MuRIL Fine-Tuned** | 0.7225 | 0.6861 | 0.6959 | 0.7015 ± 0.0154 | 70.85% |
| **mBERT Fine-Tuned** | 0.6979 | 0.6772 | 0.6785 | 0.6845 ± 0.0095 | 68.91% |

> **Why did TF-IDF + LinearSVC outperform Deep Neural Transformers?**
> Indian citizen grievances are characterized by heavy transliteration, phonetic spelling variations (e.g., *pothole* written as *paduval*, *pothol*, *pallam*), and colloquial code-mixing. Subword tokenizers in MuRIL and mBERT fragment these unseen vernacular tokens into meaningless subword units. In contrast, character n-grams ($n \in [2, 5]$) capture morphological roots reliably across scripts and typos while executing with **100x lower latency on CPU**.

### 2. Statistical Significance Testing (Paired Bootstrap)
- **Methodology**: 1,000 paired bootstrap resamples comparing the Production model against IndicBERT.
- **Mean Macro-F1 Delta**: `+0.0544` (+5.44% advantage for production classifier).
- **95% Confidence Interval**: `[+0.0282, +0.0814]`.
- **p-value**: `p = 0.0000` (statistically significant at $\alpha = 0.01$).

### 3. Temperature Scaling Probability Calibration
Raw SVM decision boundaries and neural logits suffer from severe overconfidence on ambiguous inputs.
- **Pre-Calibration Expected Calibration Error (ECE)**: `0.7513`
- **Post-Calibration ECE ($T^* = 5.00$)**: **`0.2211`** (**70.6% reduction in calibration error**)

### 4. Noise & Real-World Vernacular Robustness
Tested against simulated mobile typing jitter and acoustic transcription errors:

| Perturbation Condition | Macro-F1 | Retention Rate (%) |
| :--- | :---: | :---: |
| **Clean Test Benchmark** | 0.7514 | 100.00% |
| **Character Typos (Mobile Keypad Jitter)** | 0.7354 | **97.87%** |
| **ASR Phonetic Noise (WER ~ 15%)** | 0.7492 | **99.70%** |
| **Code-Mixed Vernacular (Hinglish / Tanglish)** | 0.6667 | **88.73%** |

### 5. CPU Inference Latency Profile (Single Core Intel/AMD)

| Pipeline Stage | p50 Latency (ms) | p95 Latency (ms) | Mean Latency (ms) |
| :--- | :---: | :---: | :---: |
| Stage 1: Speech ASR | 4.80 ms | 5.40 ms | 4.80 ms |
| Stage 2: Language Identification | 0.09 ms | 0.12 ms | 0.09 ms |
| Stage 3: Indic-English Translation | 0.06 ms | 0.10 ms | 0.05 ms |
| Stage 4: Department Classification | 5.58 ms | 6.14 ms | 5.60 ms |
| Stage 5: Priority Assessment | 2.47 ms | 3.36 ms | 2.62 ms |
| Stage 6: Calibration Scaling | 0.10 ms | 0.14 ms | 0.11 ms |
| Stage 7: Token Attribution Explainability | 60.52 ms | 90.49 ms | 63.47 ms |
| **Full End-to-End Triage Cycle** | **68.95 ms** | **99.34 ms** | **71.95 ms** |

---

## 🔁 Continuous Retraining & Safety Gate

To improve over time without degrading on edge cases, CivicRoute AI implements a continuous human-in-the-loop retraining pipeline:

```bash
python -m ml.retrain_from_feedback
```

### The Retraining Lifecycle:
1. **Officer Override**: When a municipal officer updates the department or priority of a misclassified complaint, the action is committed to `FeedbackRecord` with officer notes and timestamp.
2. **Audit Logging**: An immutable audit entry is logged to `AuditLog`.
3. **Candidate Model Training**: The retraining script aggregates baseline training data with new feedback records and fits a candidate model.
4. **Gold Regression Promotion Gate**:
   - The candidate model is evaluated on the frozen **150-case Gold Test Set** (`ml/data/gold_reference/gold_test_set.json`).
   - The Gold Test Set baseline achieves **0.9101 Macro-F1** and **92.00% Accuracy**.
   - If candidate Macro-F1 degrades below the strict quality gate threshold ($\ge 0.70$), promotion is **blocked** and production weights are untouched.
   - If verified, the candidate is atomically promoted to `ml/artifacts/models/best_model.joblib`.

---

## 🔒 Enterprise Security & GovTech Safeguards

Built with public-sector compliance and security standards:

- **Strict Role-Based Access Control (RBAC)**:
  - `CITIZEN`: Restricted to submitting grievances and viewing personal submissions. Self-registration (`POST /auth/register`) strictly hardcodes and forces the `CITIZEN` role server-side; client attempts to pass other roles are stripped and rejected.
  - `ADMIN`: Granted full administrative access (triage dashboards, analytics, review queues, audit logs). Only authenticated administrators can create new admin accounts (`POST /admin/users`). Unauthenticated calls return `401 Unauthorized`; citizen calls return `403 Forbidden`. Every admin creation is committed to `AuditLog`.
- **Last-Admin Deactivation Lock**: The system enforces that the final active administrator in the database cannot be deleted or deactivated (`HTTP 400 Bad Request`), preventing administrative lockout.
- **Argon2id Password Hashing**: Passwords are saved using Argon2id (RFC 9106), providing defense against GPU-accelerated brute-force attacks.
- **httpOnly SameSite JWT Sessions**: Authentication tokens are stored in secure, `httpOnly`, `SameSite=Lax` cookies, preventing token exfiltration via Cross-Site Scripting (XSS).
- **Brute-Force Rate Limiting**: An in-memory sliding-window rate limiter restricts `/auth/login` attempts (maximum 5 requests per minute per IP).
- **Citizen PII Masking**: Automatic regex sanitization intercepts and masks sensitive 10-digit mobile numbers and 12-digit Indian Aadhaar numbers in logs and audit trails.

---

## 📂 Project Structure

```
civicroute-ai/
├── backend/
│   ├── api/
│   │   ├── auth.py                  # Register, login, logout, current user session
│   │   ├── complaints.py            # Citizen grievance submission & tenant-isolated list
│   │   ├── admin_complaints.py      # Officer dashboard, overrides, KPIs, review queue
│   │   ├── admin_users.py           # Admin provisioning & last-admin safe deactivation
│   │   └── deps.py                  # JWT cookie authentication & RBAC dependency injectors
│   ├── core/
│   │   ├── config.py                # Environment configuration & secret keys
│   │   ├── logging.py               # Masked structured logger (Aadhaar & phone redaction)
│   │   ├── rate_limit.py            # IP-based sliding-window login rate limiter
│   │   └── security.py              # Argon2id hashing & JWT token generators
│   ├── db/
│   │   ├── database.py              # SQLAlchemy engine with SQLite WAL PRAGMAs
│   │   └── models.py                # User, Complaint, FeedbackRecord, AuditLog models
│   ├── worker/
│   │   └── pipeline_loader.py       # Singleton pipeline loader and pre-warm cache
│   ├── tests/
│   │   ├── conftest.py              # Isolated test database fixtures & API client
│   │   ├── test_auth_rbac.py        # 9 unit & security tests for RBAC, rate-limit, Argon2
│   │   └── test_complaints_flow.py  # 4 integration tests for async triage & overrides
│   ├── main.py                      # FastAPI application factory & CORS configuration
│   ├── seed.py                      # Master database seeder for admin & test citizens
│   └── demo_stream.py               # Real-time streaming simulator for live demonstrations
├── frontend/
│   ├── src/
│   │   ├── app/
│   │   │   ├── layout.tsx           # Global root layout with navigation bar & session state
│   │   │   ├── page.tsx             # Public landing page with role portals & feature overview
│   │   │   ├── login/               # Officer and citizen sign-in page
│   │   │   ├── register/            # Citizen self-registration page
│   │   │   ├── complaints/          # Citizen grievance status tracker (5s live polling)
│   │   │   │   └── new/             # Multimodal filing form (Text, Voice, Dictation)
│   │   │   └── admin/
│   │   │       ├── dashboard/       # Officer Command Center (KPIs, volume charts, search)
│   │   │       ├── complaints/[id]/ # Deep ticket diagnostic, audio player, XAI badges
│   │   │       ├── review-queue/    # Low-confidence human review queue (tau < 0.70)
│   │   │       ├── metrics/         # Interactive ML benchmark reports & charts
│   │   │       └── users/           # Officer user management & deactivation controls
│   │   ├── components/              # Badges, audio players, navbar, and metric cards
│   │   └── lib/                     # Typed API client with credentials forwarding
│   ├── package.json                 # Next.js 14, Tailwind, Lucide dependencies
│   └── tsconfig.json                # Strict TypeScript configuration
├── ml/
│   ├── artifacts/models/            # Serialized production model weights
│   ├── data/
│   │   ├── generator.py             # Multilingual corpus generator & template partitioner
│   │   ├── processed/               # Train (3,052), Val (653), Test (698) CSV datasets
│   │   ├── raw/                     # Ingested Public Grievance Dataset (HuggingFace)
│   │   └── gold_reference/          # 150-case frozen gold test set
│   ├── evaluation/
│   │   ├── metrics.py               # Macro-F1, Precision, Recall, ECE, QWK metrics
│   │   ├── latency.py               # Per-stage CPU latency profiling benchmark
│   │   ├── robustness.py            # Typo, ASR noise, and code-mixed stress tests
│   │   └── error_analysis.py        # Confusion matrices and per-department error breakdown
│   ├── experiments/
│   │   ├── runner.py                # 3-seed benchmark runner (TF-IDF, mBERT, IndicBERT, MuRIL)
│   │   ├── mlflow_tracker.py        # Local SQLite experiment tracking
│   │   └── plotter.py               # Generates all PNG evaluation charts
│   ├── models/
│   │   ├── baselines.py             # TF-IDF + LinearSVC & Rule-Based urgency models
│   │   ├── multitask.py             # Dual-head PyTorch neural classifier
│   │   ├── transformer.py           # HuggingFace transformer wrappers (MuRIL, IndicBERT)
│   │   └── explainability.py        # Token attribution feature importance extractor
│   ├── pipeline/
│   │   ├── asr.py                   # Speech ASR recognizer with acoustic fallback
│   │   ├── translation.py           # Indic-to-English translation bridge
│   │   ├── calibration.py           # TemperatureScaler with Platt sigmoid optimization
│   │   ├── selective.py             # Confidence rejection thresholding (tau = 0.70)
│   │   └── engine.py                # MultilingualRoutingPipeline orchestrator
│   ├── reports/                     # 11 Empirical JSON reports and 7 visualization PNGs
│   ├── tests/
│   │   └── test_regression.py       # Gold test set quality gate & selective routing tests
│   ├── config.py                    # Taxonomy constants, paths, and hyperparameters
│   ├── preprocessing.py             # Unicode cleaning, language detection, urgency tokens
│   └── retrain_from_feedback.py     # Continuous learning script with regression gate
├── data/audio/                      # 12 Sample regional .wav files for live demonstration
├── demo.bat                         # Dual-service Windows launcher
├── Makefile                         # Lifecycle targets (dev, test, seed, reproduce, stream)
├── docker-compose.yml               # Container deployment configuration
└── reproduce.py                     # Single-command end-to-end reproducibility script
```

---

## 🧪 Testing, Verification & API Docs

### 1. Automated Test Suite (16 Automated Tests)
Run all backend RBAC, tenant isolation, complaints lifecycle, and ML quality gate tests:

```bash
python -m pytest backend/tests/ ml/tests/ -v
```

```text
collected 16 items
backend/tests/test_auth_rbac.py::test_password_hashing PASSED                          [  6%]
backend/tests/test_auth_rbac.py::test_citizen_self_registration_forces_citizen_role PASSED [ 12%]
backend/tests/test_auth_rbac.py::test_citizen_login_and_cookie_generation PASSED        [ 18%]
backend/tests/test_auth_rbac.py::test_login_invalid_credentials PASSED                  [ 25%]
backend/tests/test_auth_rbac.py::test_citizen_cannot_access_admin_routes PASSED        [ 31%]
backend/tests/test_auth_rbac.py::test_admin_can_list_and_create_new_admin PASSED        [ 37%]
backend/tests/test_auth_rbac.py::test_cannot_deactivate_last_active_admin PASSED        [ 43%]
backend/tests/test_auth_rbac.py::test_admin_can_deactivate_other_admin_when_multiple_exist PASSED [ 50%]
backend/tests/test_auth_rbac.py::test_login_rate_limiting PASSED                        [ 56%]
backend/tests/test_complaints_flow.py::test_submit_complaint_returns_202_and_processes_background_worker PASSED [ 62%]
backend/tests/test_complaints_flow.py::test_tenant_isolation_citizens_cannot_access_others_complaints PASSED [ 68%]
backend/tests/test_complaints_flow.py::test_admin_can_view_any_complaint_and_override_department PASSED [ 75%]
backend/tests/test_complaints_flow.py::test_admin_analytics_and_review_queue PASSED     [ 81%]
ml/tests/test_regression.py::test_gold_set_regression_gate PASSED                       [ 87%]
ml/tests/test_regression.py::test_pipeline_multilingual_inference PASSED                [ 93%]
ml/tests/test_regression.py::test_selective_routing_threshold PASSED                    [100%]
================================ 16 passed in 3.18s =================================
```

### 2. Full Reproducibility Pipeline
Retrain the models from scratch, run the 3-seed benchmark, regenerate all reports/figures, seed the database, and execute the test suite in one command:

```bash
python reproduce.py
```

### 3. Interactive API Documentation
When the FastAPI backend is running, explore the interactive OpenAPI documentation:
- **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 📚 Documentation & References

- 📊 **Empirical Technical Evaluation**: [REPORT.md](REPORT.md)
- 🎥 **5-Minute Demonstration Walkthrough**: [DEMO_SCRIPT.md](DEMO_SCRIPT.md)
- 🛡️ **Judge & Evaluator Checklist**: [FAIL_SAFE_CHECKLIST.md](FAIL_SAFE_CHECKLIST.md)
- 🗂️ **Corpus Provenance & Data Card**: [ml/data/DATA_CARD.md](ml/data/DATA_CARD.md)

---

## 📄 License
This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
"# grievence-redressal" 
