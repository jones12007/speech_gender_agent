# System Architecture

The application is structured as a decoupled client-server architecture:

```
Browser Microphone (Web Audio API)
     ↓ (Raw Float32 PCM binary chunks via WebSockets)
FastAPI Backend (/ws/audio)
     ↓ (Appended to rolling 3.0s Audio Buffer)
Temporary WAV File
     ↓ (Feature Extraction: Librosa/SciPy)
Pandas DataFrame (1x20 in training column order)
     ↓ (Pre-trained Pipeline: StandardScaler -> MLP Classifier)
Numeric Class Prediction & Probabilities
     ↓ (Rolling Probability Averaging over last 5 predictions)
JSON Prediction Response
     ↓ (WebSocket)
React UI (State Update & Visualization)
```

## Key Modules
1. **Frontend (React)**: Captures audio blocks, sends them as binary, handles socket reconnects, displays predictions and probabilities.
2. **FastAPI (main.py)**: Serves health checks and handles WebSocket connection lifecycle.
3. **AudioProcessor (audio_processor.py)**: Buffers raw bytes, downsamples, and handles WAV generation.
4. **ModelService (model_service.py)**: Caches ML model artifacts and computes smoothed probability metrics.
