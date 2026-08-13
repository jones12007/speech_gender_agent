# Backend Documentation

The backend is written in Python using FastAPI.

## Key Subcomponents
1. **`main.py`**: Boots the FastAPI app, manages CORS, handles routing.
2. **`audio_processor.py`**: Manages rolling float32 buffers, ensures window size constraints (3 seconds max), and writes PCM arrays into temporary WAV formats using `soundfile`.
3. **`model_service.py`**: Loads trained pipeline weights once globally, runs features through standard scaling and MLP, and averages output probabilities over the last 5 steps to stabilize prediction labels.
4. **`websocket_handler.py`**: Receives socket data, manages temp file lifetimes, and handles exceptions.
