# 🧠 On-Device SLM Physiological Stress Detector

> **Privacy-First, Real-Time Multimodal Stress Detection System Running Entirely Local**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Privacy First](https://img.shields.io/badge/Data_Privacy-100%25_On--Device-green.svg)](#privacy--architecture)

---

## 📌 Project Overview

The **On-Device SLM Physiological Stress Detector** is an advanced, privacy-first healthcare AI application designed to monitor and analyze human physiological stress levels in real time. It combines:
1. **Facial Emotion Recognition (50% weight)** using OpenCV, MediaPipe Face Mesh, and DeepFace (with automatic FER/heuristic fallback).
2. **Vocal Acoustic Analysis (50% weight)** using SoundDevice and Librosa to compute pitch ($F_0$), RMS energy, Zero Crossing Rate (ZCR), and 13 MFCC features.
3. **On-Device Small Language Model (SLM)** recommendation engine (TinyLlama / Phi-3 Mini / Gemma 2B / SmolLM via Hugging Face `transformers` with fallback to a expert rule-based engine).
4. **Dark Glassmorphism Streamlit Dashboard** featuring Plotly animated gauges, pie charts, line graphs, bar charts, and CSV history persistence.

---

## ✨ Features

- **🛡️ 100% Privacy-First & Offline**: All video, audio, and biometric computing occurs strictly on your local CPU/GPU. No cloud dependencies or internet data leakage.
- **📷 Real-Time Facial HUD**: MediaPipe Face Mesh landmark tracking with DeepFace emotion classification & corner bounding box HUD.
- **🎙️ Acoustic Voice Analyzer**: 4-second micro-tremor voice recorder extracting $F_0$ pitch (Hz), RMS energy, and ZCR.
- **📊 Interactive Visualizations**: Plotly Gauge meter, Emotion spectrum pie chart, MFCC vector bar chart, and historical stress trend line graph.
- **💡 Personalized AI Recommendations**: Context-aware stress relief guidance powered by local Small Language Models (SLM) or rule-based de-escalation actions.
- **📜 CSV History & Analytics**: Local logging to `stress_history.csv` with export and dataset clear capability.

---

## 📁 Folder Structure

```
stress_detector/
├── app.py                     # Main Streamlit dashboard application
├── requirements.txt           # Python dependencies manifest
├── README.md                  # Detailed documentation & setup guide
├── models/
│   └── README.md              # Local SLM & vision model directory
├── utils/
│   ├── __init__.py            # Package initialization
│   ├── webcam.py              # Camera capture & MediaPipe Face Mesh solver
│   ├── emotion.py             # DeepFace & FER emotion analysis fallback
│   ├── audio.py               # SoundDevice recording & Librosa acoustic metrics
│   ├── stress.py              # Multimodal 50/50 stress fusion score engine
│   ├── recommendations.py     # Local SLM & Rule-based recommendation engine
│   └── history.py             # CSV history logging & analytical query helper
├── data/
│   └── stress_history.csv     # Local persistent stress database
└── assets/
    └── style.css              # Glassmorphism dark-theme CSS stylesheet
```

---

## 🛠️ Requirements & Installation

### Prerequisites
- **Python 3.11+**
- Webcam & Microphone connected to your computer
- macOS, Linux, or Windows 10/11

### Step 1: Clone or Navigate to Project
```bash
cd stress_detector
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 How to Run

Launch the Streamlit web application dashboard with a single command:

```bash
streamlit run app.py
```

The application will open automatically in your browser at `http://localhost:8501`.

---

## 📊 Stress Score Calculation

$$\text{Final Stress Score} = (0.50 \times \text{Facial Emotion Score}) + (0.50 \times \text{Voice Acoustic Score})$$

| Stress Score Range | Classification | Color Indicator | Action Level |
|---|---|---|---|
| **0 – 30%** | **Low Stress** | 🟢 Emerald Green (`#10B981`) | Maintain healthy routine, stay hydrated |
| **31 – 60%** | **Moderate Stress** | 🟡 Amber Yellow (`#F59E0B`) | Short walk, 4-7-8 deep breathing, screen break |
| **61 – 100%** | **High Stress** | 🔴 Rose Red (`#EF4444`) | Immediate rest, guided meditation, reduce workload |

---

## 🖼️ Dashboard Screenshots Placeholder

```
+-------------------------------------------------------------------+
| 🧠 On-Device SLM Physiological Stress Detector                    |
| [ 🛡️ 100% Offline & Private Processing ]                           |
+------------------------------------+------------------------------+
| 📷 Facial Vision HUD (MediaPipe)   | 🎙️ Voice Acoustic Analysis   |
| [ Happy (94.2%) ]                  | [ Pitch: 168Hz | RMS: 0.038 ]  |
+------------------------------------+------------------------------+
| 📊 Plotly Stress Gauge Meter       | 💡 AI Recommendation Card    |
| [ 🟢 12.8% - LOW STRESS ]          | "Maintain routine & posture" |
+-------------------------------------------------------------------+
```

---

## 🔮 Future Enhancements & Roadmap

- [ ] **Wearable Sensor Integration**: Bluetooth LE synchronization with Apple Watch, Garmin, and Fitbit for real-time PPG / HRV.
- [ ] **Continuous Galvanic Skin Response (GSR)**: Hardware integration with skin conductance sensors.
- [ ] **Multimodal Offline Chatbot**: Full interactive voice conversational agent powered by local SLM for real-time therapy sessions.
- [ ] **Mobile App Port**: Cross-platform Flutter / React Native build using ONNX Runtime.

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.
