"""
model_service.py
----------------
Loads the pre-trained ML model, scaler, and label encoder once on startup,
and handles audio feature extraction and inference. It also implements
probability-based smoothing over a rolling history of recent predictions.
"""

import sys
import os
from collections import deque
import numpy as np

# Ensure the root directory is in the path to import src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predictor import load_artifacts, PredictionResult, ModelNotFoundError, FeatureMismatchError
from src.feature_extraction import extract_features, features_to_vector, get_audio_metadata
from src.preprocessing import FEATURE_COLUMNS

_cached_artifacts = None

def get_shared_artifacts():
    global _cached_artifacts
    if _cached_artifacts is None:
        _cached_artifacts = load_artifacts()
    return _cached_artifacts

class ModelService:
    def __init__(self, smoothing_window: int = 5):
        # Load the artifacts once (using the cached global function)
        self.pipeline, self.label_encoder, self.model_name = get_shared_artifacts()
        self.smoothing_window = smoothing_window
        # History queue to store recent prediction probabilities for smoothing
        self.history = deque(maxlen=smoothing_window)

    def predict(self, wav_path: str) -> dict:
        """
        Extract features from the WAV file and run the model prediction.
        Returns a dict with smoothed predictions and confidence values.
        """
        # Extract features
        features = extract_features(wav_path)
        audio_meta = get_audio_metadata(wav_path)
        X = features_to_vector(features)

        if X.shape[1] != len(FEATURE_COLUMNS):
            raise FeatureMismatchError(
                f"Extracted {X.shape[1]} features but the model expects {len(FEATURE_COLUMNS)}."
            )

        # Run pipeline inference
        pred_encoded = self.pipeline.predict(X)[0]
        raw_predicted_class = str(self.label_encoder.inverse_transform([pred_encoded])[0])

        confidence = None
        probabilities = None

        if hasattr(self.pipeline, "predict_proba"):
            proba = self.pipeline.predict_proba(X)[0]
            probabilities = {
                str(self.label_encoder.inverse_transform([i])[0]): float(p)
                for i, p in enumerate(proba)
            }
            confidence = float(np.max(proba))
            
            # Add to history for smoothing
            self.history.append(probabilities)
        else:
            # If model doesn't support predict_proba, fallback to raw prediction
            self.history.append({raw_predicted_class: 1.0})

        # Calculate smoothed prediction
        smoothed_prediction, smoothed_confidence = self._get_smoothed_prediction(raw_predicted_class, confidence)

        return {
            "prediction": smoothed_prediction,
            "confidence": smoothed_confidence,
            "raw_prediction": raw_predicted_class,
            "raw_confidence": confidence,
            "probabilities": probabilities,
            "features": features,
            "audio_metadata": audio_meta,
            "model_name": self.model_name
        }

    def _get_smoothed_prediction(self, raw_predicted_class: str, raw_confidence: float | None) -> tuple[str, float | None]:
        """
        Calculate the smoothed class and confidence by averaging the probabilities
        in the rolling history.
        """
        if not self.history:
            return raw_predicted_class, raw_confidence

        # Get all unique classes
        classes = list(self.history[0].keys())
        avg_probs = {}

        for cls in classes:
            probs = [step.get(cls, 0.0) for step in self.history]
            avg_probs[cls] = float(np.mean(probs))

        # Smoothed prediction is the class with highest average probability
        smoothed_prediction = max(avg_probs, key=avg_probs.get)
        smoothed_confidence = avg_probs[smoothed_prediction]

        return smoothed_prediction, smoothed_confidence

    def clear_history(self):
        """
        Clear the smoothing history queue.
        """
        self.history.clear()
