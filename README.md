# VocalSentinel

Real-time audio deepfake and liveness detection using FastAPI, WebSockets, PyTorch, and a browser microphone stream.

## Project Structure

- `src/audio_processing.py` — Converts 16 kHz mono audio into normalized log-Mel spectrograms.
- `src/model.py` — PyTorch classifier (`VocalSentinelClassifier`) for authentic vs. synthetic voice detection.
- `src/websocket_server.py` — FastAPI WebSocket server (`/ws/analyze`) that scores incoming 16-bit PCM audio chunks.
- `models/train_colab.py` — Trains the model (`--mode local` for quick tests, `--mode real-lite` for streaming `ASVspoof2019_LA` samples).
- `frontend/index.html` — Browser UI that streams microphone audio and shows live status and confidence.

## How to Run Locally (Windows)

1. Start the Backend (Terminal 1)

```powershell
.\venv\Scripts\uvicorn.exe src.websocket_server:app --host 127.0.0.1 --port 8000


2. Start the Frontend (Terminal 2)
PowerShell
.\venv\Scripts\python.exe -m http.server 3000 --directory frontend