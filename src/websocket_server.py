import json
from pathlib import Path
import torch
import torch.nn.functional as F
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from src.audio_processing import AudioFeatureExtractor
from src.model import VocalSentinelClassifier

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "models" / "vocal_sentinel_weights.pth"

app = FastAPI(title="VocalSentinel Stream Engine")

extractor = AudioFeatureExtractor()
model = VocalSentinelClassifier()
weights_loaded = False
if WEIGHTS_PATH.is_file():
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    weights_loaded = True
    print(f"[VocalSentinel] Loaded model weights from {WEIGHTS_PATH}")
else:
    print(f"[VocalSentinel] Warning: Weights not found at {WEIGHTS_PATH}; using uninitialized weights.")
model.eval()


@app.get("/")
async def root():
    return {
        "status": "online",
        "system": "VocalSentinel Audio Engine",
        "weights_loaded": weights_loaded,
    }


@app.websocket("/ws/analyze")
async def analyze_audio_stream(websocket: WebSocket):
    await websocket.accept()
    print("[VocalSentinel] Client connected to live stream.")

    try:
        while True:
            audio_bytes = await websocket.receive_bytes()
            if not audio_bytes:
                continue

            spectrogram = extractor.extract_mel_spectrogram(audio_bytes)

            with torch.no_grad():
                logits = model(spectrogram)
                probabilities = F.softmax(logits, dim=1).squeeze(0)

                real_score = float(probabilities[0])
                synthetic_score = float(probabilities[1])

            payload = {
                "is_synthetic": synthetic_score > 0.5,
                "confidence": round(max(real_score, synthetic_score) * 100, 2),
                "scores": {
                    "authentic": round(real_score, 4),
                    "synthetic": round(synthetic_score, 4),
                },
            }

            await websocket.send_text(json.dumps(payload))

    except WebSocketDisconnect:
        print("[VocalSentinel] Client disconnected.")
    except Exception as e:
        print(f"[VocalSentinel] Error: {e}")
        await websocket.close()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.websocket_server:app", host="127.0.0.1", port=8000, reload=True)