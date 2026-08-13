# Testing Guide

We maintain a test suite powered by `pytest`.

## Running the Tests
To run all tests (baseline and new backend unit tests), execute:
```bash
venv/Scripts/python -m pytest
```

## Coverage Areas
- **Feature Extraction**: Verifies spectral and frequency calculation outputs.
- **Model Predictor**: Verifies file reading and classification outputs.
- **FastAPI Endpoints**: Tests HTTP `/health` and WebSocket mock handshakes.
- **Prediction Smoothing**: Tests averaging math logic.
