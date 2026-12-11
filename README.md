<div align="center">

# 🛡️ VocalSentinel

### Real-time voice deepfake & liveness detection, running 100% on your own machine.

*Speak into your mic. Get a verdict in under a second. No cloud, no uploads.*

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-WebSocket-009688?logo=fastapi&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CNN-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-baseline-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="Local first" src="https://img.shields.io/badge/privacy-local--first-2B593F">
  <img alt="Languages" src="https://img.shields.io/badge/speech-English%20%7C%20Hindi%20%7C%20Hinglish-8C2D27">
  <img alt="Status" src="https://img.shields.io/badge/status-active%20development-blue">
</p>

</div>

---

## ✨ Why VocalSentinel?

AI voice cloning now needs only seconds of audio. Phone scams, fake "CEO calls" and voice-based KYC bypasses are real and growing. VocalSentinel is a hands-on, **local-first** detector that listens to a live microphone stream and tells you whether the voice sounds **Real** or **Synthetic / Fake**.

| | Feature | Details |
|---|---|---|
| 🎙️ | **Live mic streaming** | Browser captures 16 kHz mono PCM16 and streams it over a WebSocket |
| ⚡ | **Low-latency verdicts** | Per-chunk scoring with a rolling smoothing window so the UI does not flicker |
| 🤫 | **Smart silence gate** | RMS/dBFS gating shows *Quiet (No Speech)* instead of guessing on room noise |
| 🔒 | **Private by design** | Audio never leaves `127.0.0.1` |
| 🌏 | **Multilingual focus** | Built and tested with English, Hindi and Hinglish speech in mind |
| 🧪 | **Swappable brains** | Mel-spectrogram CNN today, MFCC + Random Forest / XGBoost baseline next, SSL (wav2vec 2.0) later |
| 📈 | **Live waveform + level meter** | See exactly what the model is hearing |
| 🧾 | **Technical details panel** | WebSocket URL, sample rate, chunk latency and recent check history |

---

## 🧠 How It Works

```mermaid
flowchart LR
    A[🎤 Browser mic<br/>16 kHz mono] --> B[Float32 → Int16 PCM]
    B -->|WebSocket<br/>binary frames| C[⚡ FastAPI<br/>/ws/analyze]
    C --> D[Rolling audio buffer]
    D --> E[Feature extraction<br/>log-Mel / MFCC]
    E --> F[🧠 Classifier]
    F -->|JSON scores| G[🖥️ Live verdict UI]
    G --> H{Smoothing +<br/>hysteresis}
    H --> I[✅ Real Voice]
    H --> J[🚨 Synthetic / Fake]
```

**Response contract** (stable across model upgrades):

```json
{
  "is_synthetic": true,
  "confidence": 94.12,
  "scores": { "authentic": 0.0588, "synthetic": 0.9412 }
}
```

---

## 🗂️ Project Structure

```
VocalSentinel/
├── frontend/                 # Editorial-style browser UI
│   ├── index.html
│   ├── styles.css
│   └── app.js                # Mic capture, PCM encoding, WS client, silence gate, smoothing
├── src/
│   ├── audio_processing.py   # PCM bytes → normalized log-Mel features
│   ├── model.py              # VocalSentinelClassifier (2D CNN)
│   └── websocket_server.py   # FastAPI + WebSocket inference engine
├── models/
│   ├── train_colab.py        # local / colab / real-lite training modes
│   └── vocal_sentinel_weights.pth
├── training/                 # 🚧 Classical pipeline (roadmap, see below)
└── requirements.txt
```

---

## 🚀 Quick Start (Windows PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Terminal 1: backend
.\venv\Scripts\uvicorn.exe src.websocket_server:app --host 127.0.0.1 --port 8000

# 3. Terminal 2: frontend
.\venv\Scripts\python.exe -m http.server 3000 --directory frontend
```

Open **http://127.0.0.1:3000**, click **Start Voice Check**, allow the microphone and speak normally.

<details>
<summary><b>macOS / Linux</b></summary>

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn src.websocket_server:app --host 127.0.0.1 --port 8000 &
python -m http.server 3000 --directory frontend
```

</details>

---

## 🎛️ UI States

| State | Meaning |
|---|---|
| **Ready to Check** | Mic is off, nothing is sent |
| **Connecting… / Listening…** | WebSocket opening or waiting for speech |
| **Quiet (No Speech)** | Level is below the speech threshold, so no verdict is shown |
| **Real Voice** | Smoothed synthetic score below 0.45 |
| **Synthetic / Fake Voice** | Smoothed synthetic score above 0.55 |

The 0.45–0.55 band is deliberate **hysteresis**, so the verdict only flips when the evidence is clear.

---

## 🏋️ Training

```bash
# Fast smoke test on procedural audio (pipeline check only, not a real detector)
python models/train_colab.py --mode local

# Stream a balanced subset of ASVspoof2019 LA
python models/train_colab.py --mode real-lite --samples-per-class 500 --epochs 10
```

> ⚠️ **Honest note:** models trained only on benchmark corpora often fail on live laptop-mic audio. That is the *domain gap* problem, and it is the focus of the roadmap below.

---

## 🧭 Roadmap

- [x] Live WebSocket streaming pipeline
- [x] Editorial UI with waveform, level meter and silence gating
- [x] Verdict smoothing with hysteresis
- [ ] **Step 1:** `training/step1_standardize_audio.py` (16 kHz mono, silence-trimmed, 3 s clips)
- [ ] **Step 2:** `training/step2_extract_features.py` (MFCC + spectral features, `features.csv`)
- [ ] **Step 3:** `training/step3_train_baseline.py` (leak-free split, RandomForest/XGBoost)
- [ ] **Step 4:** `training/step4_predict.py` CLI and backend integration
- [ ] Rolling 2–3 s active-speech ring buffer in the WebSocket server
- [ ] Own-microphone dataset (real + replayed synthetic) in English / Hindi / Hinglish
- [ ] Augmentation: noise, room reverb, codecs, mic/speaker channel simulation
- [ ] Pretrained SSL front-end (wav2vec 2.0 / XLS-R) with a light classification head
- [ ] Proper evaluation: EER, ROC, cross-dataset and per-speaker reports
- [ ] AudioWorklet capture (replace `ScriptProcessorNode`)
- [ ] Docker image and one-command demo

---

## 📏 Evaluation Philosophy

Accuracy on the training distribution means very little for deepfake detection. VocalSentinel results should always be reported as:

- **EER** (equal error rate) and **false-accept / false-reject rates** at the chosen threshold
- **Speaker-disjoint** train/test splits
- **Cross-dataset** testing (train on one corpus, test on another)
- **Live-mic** testing with your own voice and TTS played through speakers

---

## ⚠️ Limitations & Responsible Use

- This is a research/learning project, **not** a forensic tool or a security guarantee.
- No detector is perfect, and new voice generators will evade older detectors. Expect false positives and false negatives.
- Do not use a single verdict to accuse someone or to make a high-stakes decision.
- Audio is processed locally; if you add recording features, get consent from everyone being recorded.

---

## 🤝 Contributing

Ideas, datasets, bug reports and PRs are welcome. Good first issues: add a CORS config, write unit tests for `AudioFeatureExtractor`, or contribute Hindi/Hinglish test clips you have the rights to share.

## 📜 License

Add a `LICENSE` file (MIT is a good default for a project like this).

<div align="center">

**Built with curiosity by [@SteveAI-git](https://github.com/SteveAI-git)** · If this helped you, drop a ⭐

</div>
