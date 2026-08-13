# Changelog

## [1.1.0] - Upgrade to Continuous Real-Time App
### Added
- Created `backend/` folder containing a FastAPI application.
- Added real-time binary audio stream support via WebSockets (`/ws/audio`).
- Added rolling PCM audio buffer accumulator with temporary file converter (`audio_processor.py`).
- Added cached global loading for models and rolling probability average smoothing (`model_service.py`).
- Created `frontend/` containing a React + Vite application.
- Developed dark-theme glassmorphic frontend UI with pulsating live visualizer.
- Created comprehensive `project_documentation/` and `submission/` libraries.
- Added backend and smoothing unit tests in `tests/test_backend.py`.

### Preserved
- Preserved the pre-trained MLP model pipeline (`models/best_model.pkl`).
- Reused the exact same acoustic feature extraction modules (`src/feature_extraction.py`).
- Kept the original Streamlit file-upload application (`app.py`).
