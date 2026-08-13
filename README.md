# Speech-Based Gender Recognition Agent (Upgraded)

An end-to-end voice analysis system that classifies voice patterns in real time. It features a continuous streaming React frontend, a FastAPI WebSocket backend, and uses the pre-trained scikit-learn MLP (Multi-Layer Perceptron) model pipeline to evaluate 20 acoustic features dynamically.

---

## 📸 Real-Time Application Architecture

```
                    Browser Microphone
                             │
                             ▼ (Raw Float32 PCM binary chunks)
                    Vite React Client
                             │
                             ▼ (WebSockets /ws/audio)
                     FastAPI Backend
                             │
                    [AudioProcessor]
                    (Accumulates rolling 3.0s buffer)
                             │
                             ▼ (Temp WAV File)
                    [Feature Extraction] (Librosa & SciPy)
                             │
                             ▼ (Aligns 1x20 Feature Vector)
                    [MLP Model Pipeline] (StandardScaler & MLP)
                             │
                             ▼ (Smoothes output probabilities)
                    JSON Result Out
                             │
                             ▼ (WebSockets)
                      Glassmorphic UI
```

---

## 🛠️ Key Upgrade Features

1. **Continuous Real-Time Streaming**: Capture voice directly from your browser mic. No more static file uploads.
2. **FastAPI WebSockets Backend**: Highly responsive backend processing raw binary audio chunks.
3. **Rolling Window DSP**: Audio is aggregated in a 3-second rolling window on the backend to guarantee stable feature extraction.
4. **Prediction Label Smoothing**: Rolling class probability averaging over the last 5 cycles prevents jittery transitions.
5. **Modern Glassmorphic UI**: High-fidelity dark mode dashboard with an interactive sound level indicator.
6. **Robust Fallbacks**: Preserved the original upload-based Streamlit application (`app.py`) for fallback usage.

---

## 📦 Tech Stack

- **Frontend**: React (Vite), Web Audio API, Vanilla CSS.
- **Backend**: FastAPI, Uvicorn, WebSockets.
- **DSP & Feature Extraction**: Librosa, SciPy, NumPy, Soundfile.
- **Machine Learning**: Scikit-Learn (MLP, Scaler).
- **Testing**: Pytest, FastAPI TestClient, HTTPX.

---

## 🚀 Installation & Setup

### 1. Python Environment Setup
Activate the project's virtual environment and install dependencies:
```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# Install dependencies (targeted to avoid Jupyter path limit issues on Windows)
pip install numpy pandas scikit-learn xgboost librosa soundfile joblib scipy pytest fastapi python-multipart streamlit uvicorn websockets httpx
```

### 2. Frontend Setup
Navigate to the `frontend/` directory and install the Node packages:
```bash
cd frontend
npm install
cd ..
```

---

## 🖥️ How to Run

### 1. Run the FastAPI Backend
Start Uvicorn from the project root directory:
```bash
venv\Scripts\python -m uvicorn backend.main:app --reload --port 8000
```
Verify that the service is running by navigating to [http://localhost:8000/health](http://localhost:8000/health).

### 2. Run the React Frontend
Start Vite from the `frontend/` directory:
```bash
cd frontend
npm run dev
```
Open [http://localhost:5173/](http://localhost:5173/) in your web browser.

### 3. Run the Fallback Streamlit App
If you still want to use the file-upload Streamlit application:
```bash
venv\Scripts\python -m streamlit run app.py
```

---

## 🎙️ How to Use

1. Navigate to the React web app.
2. Click **Start Listening** on the Controls panel.
3. **Grant microphone permission** in the browser prompt.
4. Speak clearly into the microphone. You will see the visualizer circle pulse in response to your voice volume.
5. Review the **Predicted Voice Class** (female / male) and confidence gauge. The classification updates every 500ms using a rolling average.
6. Check the **Rolling Inference Timeline** at the bottom to see past records.
7. Click **Stop Listening** to end recording and close the WebSocket connection.

---

## 🧪 Running the Test Suite

We use `pytest` for all unit testing. To run both original predictor tests and new backend stream/endpoint tests, execute:
```bash
venv\Scripts\python -m pytest
```

---

## ⚠️ Limitations & Interpretation Guidelines

- **Predicted Voice Class**: The classification is purely a statistical pattern match based on the acoustic properties of the recording (pitch, frequencies, spectral entropy) matching a specific dataset. It does not determine or make claims about a person's biological sex or gender identity.
- **Microphone & Ambient Noise**: The model performs feature extraction under a 30dB silence threshold. High background noise, poor microphone frequency response, or room echo can affect predictions.
- **Insufficient Speech**: To prevent forced predictions, if there is not enough usable speech (e.g. during silence or whispers), the display will show `Insufficient speech`.
