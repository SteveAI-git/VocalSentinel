# VocalSentinel

Real-time audio deepfake and liveness detection using FastAPI, WebSockets, PyTorch, and a browser microphone stream.

## Project Overview

VocalSentinel is organized into three main development tracks:
- **Frontend Design (`frontend/`):** User interface, controls, styling, and live voice/status feedback.
- **Backend & Functionality (`src/`):** WebSocket streaming, audio preprocessing, and live inference scoring.
- **Model Training & Voice Data (`models/`):** Offline training pipelines and real, synthetic, replay, and bilingual (Hindi/English/Hinglish) voice datasets.

## Project Structure

### Backend & ML Core
- `src/audio_processing.py` — Converts 16 kHz mono audio into normalized log-Mel spectrograms.
- `src/model.py` — PyTorch classifier (`VocalSentinelClassifier`) for authentic vs. synthetic voice detection.
- `src/websocket_server.py` — FastAPI WebSocket server (`/ws/analyze`) that scores incoming 16-bit PCM audio chunks.
- `models/train_colab.py` — Trains the model (`--mode local` for quick tests, `--mode real-lite` for streaming `ASVspoof2019_LA` samples).

### Frontend (Browser UI)
- `frontend/index.html` — Main browser page for starting/stopping voice checks and viewing live results.
- `frontend/styles.css` — Styles the layout, color hierarchy, and responsive controls.
- `frontend/app.js` — Captures 16 kHz mono microphone audio, streams PCM chunks over WebSockets, and updates the UI.

## How to Run Locally (Windows)

### 1. Start the Backend (Terminal 1)

```powershell
.\venv\Scripts\uvicorn.exe src.websocket_server:app --host 127.0.0.1 --port 8000
```

### 2. Start the Frontend (Terminal 2)

```powershell
.\venv\Scripts\python.exe -m http.server 3000 --directory frontend
```

Once both terminals are running, open `http://127.0.0.1:3000` in your browser and allow microphone access to start live detection.