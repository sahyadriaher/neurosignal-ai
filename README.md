# NeuroSignal AI – Human Body Intelligence System

> **Understand the signals. Discover the patterns. Advance biomedical research.**  
> *An open-source, locally hosted biomedical intelligence and translational research platform for physiological signal processing, clinical data integration, and patient-independent machine learning.*

---

## 1. Overview

**NeuroSignal AI – Human Body Intelligence System** is an academic and scientific research platform built to study cross-system human physiology on a standard workstation without paid APIs, subscriptions, or cloud dependencies. The system executes real-time signal processing, automated signal quality gating, standards-based clinical interoperability, and uncertainty-calibrated machine learning directly on authentic biomedical datasets.

---

## 2. Core Capabilities (6 Integrated Workspaces)

1. **EEG Intelligence Lab (`MNE-Python` + `SciPy`):** Ingests `.edf`/`.bdf` recordings (verified on **PhysioNet CHB-MIT**), applies configurable bandpass (`1–45 Hz`) and notch (`50/60 Hz`) filters, detects artifacts (`>150 µV`), and computes Welch PSD + **Delta, Theta, Alpha, Beta, and Gamma** band powers.
2. **ECG & Cardiorespiratory Lab (`WFDB` + `SciPy`):** Processes PhysioNet WFDB (`.hea`/`.dat`/`.atr`) and `.csv` waveforms (verified on **MIT-BIH Arrhythmia**), detecting R-peaks and computing **Heart Rate (BPM)**, **HRV (`SDNN`, `RMSSD`)**, RR tachograms, and **Respiratory Rate**.
3. **Clinical Labs & Evidence-Gate Triage:** Evaluates 8 clinical biomarkers (**Glucose, HbA1c, Temperature, SBP/DBP, SpO2, WBC, CRP**), automatically links saved EEG/ECG metrics by `Subject ID`, separates measured values from heuristic research indicators, and flags missing confirmatory tests.
4. **Patient-Independent Machine Learning Trainer (`Scikit-learn`):** Trains `RandomForestClassifier` pipelines using `GroupKFold` grouped by `subject_id` to prevent cross-subject data leakage, reporting **Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix**, and **Feature Importances**.
5. **Research History & Multi-Format Reporting (`SQLite`):** Persists all multimodal runs locally in `backend/neurosignal.db` and exports **JSON** and **Markdown** research reports.
6. **Translational & Clinical Safety Lab:**
   - **Real-Time Live Streaming Ingestion (`WebSockets` / `LSL` / PhysioNet Replay):** Streams live 2-second sliding windows with real-time SQI and R-peak/artifact detection.
   - **Automated `0–100% SQI` & MNE `FastICA`:** Evaluates channel signal quality, strips ocular/muscle artifacts via Independent Component Analysis, and blocks poor leads (`SQI < 60%`).
   - **Hospital Clinical Interoperability:** Generates **Hospital-Style Printable Medical Reports**, **HL7 FHIR R4 Bundles (`JSON`)** mapped to **LOINC/UCUM** codes, and **EDF+ Time-Stamped Annotation Tracks**.
   - **Calibrated Uncertainty & Out-of-Distribution (OOD) Drift Detection:** Uses `CalibratedClassifierCV` and feature Z-score drift (`|Z| > 3.0`) to flag uncertain predictions (`0.40–0.60`) and defer them to human clinicians.

---

## 3. Technology Stack

- **Frontend:** React 18, TypeScript, Vite, Tailwind CSS, Plotly.js, Lucide Icons
- **Backend:** Python 3.14, FastAPI, Uvicorn, WebSockets
- **Scientific Libraries:** MNE-Python, WFDB, SciPy, NumPy, Pandas, Scikit-learn
- **Database & Standards:** SQLite (`neurosignal.db`), HL7 FHIR R4 (LOINC/UCUM), EDF+

---

## 4. Quick Start

Double-click **`Start-NeuroSignal-AI.bat`** to start both the FastAPI backend (`http://127.0.0.1:8000`) and Vite frontend (`http://localhost:5173/`) automatically.

---

## 5. Scientific & Clinical Disclaimer

**NeuroSignal AI** is developed strictly for academic and scientific research decision-support. It is **not** a certified medical device and does not replace physician evaluation or clinical diagnostic equipment.
