"""
test_backend.py
---------------
Unit tests for the FastAPI backend components (FastAPI application, AudioProcessor, and ModelService).
"""

import sys
import os
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

# Ensure the project root is in the python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.audio_processor import AudioProcessor
from backend.model_service import ModelService
from backend.main import app

def test_health_check():
    """
    Test the FastAPI HTTP health check endpoint.
    """
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "service" in data
    assert "speech-gender-recognition-agent-backend" in data["service"]

def test_audio_processor_buffering():
    """
    Test that AudioProcessor accumulates PCM chunks and trims boundaries.
    """
    processor = AudioProcessor(max_seconds=2.0)
    assert len(processor.buffer) == 0
    
    # Add a small chunk (0.5 seconds at 16000 Hz = 8000 samples)
    sr = 16000
    chunk1 = np.zeros(8000, dtype=np.float32)
    processor.append_chunk(chunk1)
    assert len(processor.buffer) == 8000
    
    # Add another large chunk exceeding the max buffer capacity (32000 samples = 2.0 seconds)
    chunk2 = np.ones(32000, dtype=np.float32)
    processor.append_chunk(chunk2)
    
    # The active window should be restricted to exactly 2 seconds of audio (32000 samples)
    window = processor.get_window(sr)
    assert len(window) == int(2.0 * sr)
    
    # Test minimum audio threshold checks
    assert processor.has_minimum_audio(sr, min_seconds=1.0) is True
    assert processor.has_minimum_audio(sr, min_seconds=3.0) is False

def test_audio_processor_wav_conversion(tmp_path):
    """
    Test that the audio processor can successfully write current buffers to temporary WAV files.
    """
    processor = AudioProcessor()
    sr = 16000
    chunk = np.sin(2 * np.pi * 100 * np.linspace(0, 1.5, int(sr * 1.5)))
    processor.append_chunk(chunk.astype(np.float32))
    
    temp_wav = processor.save_to_temp_wav(sr)
    assert os.path.exists(temp_wav)
    assert temp_wav.endswith(".wav")
    
    # Verify file can be read and matches buffer length
    data, read_sr = sf.read(temp_wav)
    assert read_sr == sr
    assert len(data) == len(chunk)
    
    # Cleanup file
    os.remove(temp_wav)

def test_model_service_inference_and_smoothing(tmp_path):
    """
    Test that ModelService correctly classifies speech files and applies probability smoothing.
    """
    # 1. Setup a valid sample WAV file (sine wave mixture representing voice fundamental frequencies)
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5))
    y = 0.5 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 300 * t)
    wav_path = os.path.join(tmp_path, "sample.wav")
    sf.write(wav_path, y.astype(np.float32), sr)

    # 2. Instantiate service
    service = ModelService(smoothing_window=3)
    assert service.model_name is not None
    
    # 3. Predict first cycle
    res1 = service.predict(wav_path)
    assert "prediction" in res1
    assert res1["prediction"] in ("male", "female")
    assert res1["confidence"] is not None
    assert 0.0 <= res1["confidence"] <= 1.0
    assert len(service.history) == 1

    # 4. Predict second cycle to check history accumulation
    res2 = service.predict(wav_path)
    assert len(service.history) == 2

    # 5. Clear history
    service.clear_history()
    assert len(service.history) == 0
