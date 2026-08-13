"""
predictor.py
------------
The "prediction engine" of the AI agent. Loads the trained pipeline
(scaler + classifier) and label encoder once, then exposes a single
predict() function that:
  1. Extracts acoustic features from a .wav file (feature_extraction.py)
  2. Puts them in the exact column order the model expects (preprocessing.py)
  3. Runs the pipeline's .predict() / .predict_proba()
  4. Maps the numeric prediction back to a human-readable class name

Important: the ML model is the ONLY thing that decides the class.
Nothing here calls an LLM to "reason about" the audio -- this file is a
plain, deterministic function of (audio features) -> (class, confidence).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import joblib
import numpy as np

from .feature_extraction import extract_features, features_to_vector, get_audio_metadata
from .preprocessing import FEATURE_COLUMNS

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


class ModelNotFoundError(Exception):
    pass


class FeatureMismatchError(Exception):
    pass


@dataclass
class PredictionResult:
    predicted_class: str
    confidence: float | None
    probabilities: dict | None
    features: dict
    audio_metadata: dict
    model_name: str


def _model_paths():
    return {
        "best_model": os.path.join(MODELS_DIR, "best_model.pkl"),
        "label_encoder": os.path.join(MODELS_DIR, "label_encoder.pkl"),
        "feature_names": os.path.join(MODELS_DIR, "feature_names.pkl"),
        "best_model_name": os.path.join(MODELS_DIR, "best_model_name.json"),
    }


def load_artifacts():
    """
    Load the trained pipeline + label encoder + feature name list from
    disk. Raises a clear, catchable error if training hasn't been run yet
    (rather than a raw FileNotFoundError bubbling up into the Streamlit UI).
    """
    paths = _model_paths()
    missing = [p for p in [paths["best_model"], paths["label_encoder"], paths["feature_names"]] if not os.path.exists(p)]
    if missing:
        raise ModelNotFoundError(
            "Trained model files are missing: "
            f"{missing}. Run `python src/train_models.py` first."
        )

    pipeline = joblib.load(paths["best_model"])
    label_encoder = joblib.load(paths["label_encoder"])
    trained_feature_names = joblib.load(paths["feature_names"])

    if trained_feature_names != FEATURE_COLUMNS:
        raise FeatureMismatchError(
            "The feature list saved during training does not match the "
            "current FEATURE_COLUMNS in preprocessing.py. Re-train the "
            "model or reconcile the column list before predicting."
        )

    model_name = "best_model"
    if os.path.exists(paths["best_model_name"]):
        import json
        with open(paths["best_model_name"]) as f:
            model_name = json.load(f).get("best_model", "best_model")

    return pipeline, label_encoder, model_name


def predict_from_wav(wav_path: str) -> PredictionResult:
    """
    Full inference flow for one uploaded .wav file.
    Raises ValueError / ModelNotFoundError / FeatureMismatchError with
    clear messages on any failure -- the Streamlit layer is responsible
    for catching these and showing a friendly message instead of a
    traceback.
    """
    pipeline, label_encoder, model_name = load_artifacts()

    features = extract_features(wav_path)
    audio_meta = get_audio_metadata(wav_path)
    X = features_to_vector(features)

    if X.shape[1] != len(FEATURE_COLUMNS):
        raise FeatureMismatchError(
            f"Extracted {X.shape[1]} features but the model expects {len(FEATURE_COLUMNS)}."
        )

    pred_encoded = pipeline.predict(X)[0]
    predicted_class = label_encoder.inverse_transform([pred_encoded])[0]

    confidence = None
    probabilities = None
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(X)[0]
        probabilities = {
            label_encoder.inverse_transform([i])[0]: float(p)
            for i, p in enumerate(proba)
        }
        confidence = float(np.max(proba))

    return PredictionResult(
        predicted_class=str(predicted_class),
        confidence=confidence,
        probabilities=probabilities,
        features=features,
        audio_metadata=audio_meta,
        model_name=model_name,
    )
