# Project Structure

```
speech_gender_agent/
│
├── backend/
│   ├── main.py                  # FastAPI app entrypoint
│   ├── model_service.py         # Prediction smoothing and model wrapper
│   ├── audio_processor.py       # Rolling PCM audio buffer accumulator
│   ├── websocket_handler.py     # WebSocket message handler
│   └── requirements.txt         # FastAPI dependencies
│
├── data/
│   ├── agent_logs.db            # SQLite log database for predictions
│   └── voice.csv                # Tabular acoustic feature dataset
│
├── frontend/
│   ├── src/
│   │   ├── App.css              # Glassmorphic dark UI styles
│   │   ├── App.jsx              # React frontend core
│   │   └── main.jsx
│   ├── index.html
│   ├── package.json
│   └── vite.config.js
│
├── models/
│   ├── best_model.pkl           # Pre-trained MLP model pipeline
│   ├── best_model_name.json
│   ├── label_encoder.pkl
│   └── ...
│
├── reports/
├── src/                         # Core ML utilities
│   ├── predictor.py
│   ├── feature_extraction.py
│   └── ...
│
├── tests/                       # Unit tests
├── project_documentation/       # Comprehensive markdown docs
├── submission/                  # Submission deliverables
├── app.py                       # Streamlit fallback application
├── README.md                    # Updated root readme
└── requirements.txt             # Primary Python requirements
```
