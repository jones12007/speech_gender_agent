import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import soundfile as sf
import pytest

from src.feature_extraction import extract_features, features_to_vector, get_audio_metadata
from src.preprocessing import FEATURE_COLUMNS


@pytest.fixture
def sample_wav(tmp_path):
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5))
    y = 0.5 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 300 * t)
    path = tmp_path / "sample.wav"
    sf.write(str(path), y.astype(np.float32), sr)
    return str(path)


def test_extract_features_returns_all_columns(sample_wav):
    features = extract_features(sample_wav)
    for col in FEATURE_COLUMNS:
        assert col in features
        assert isinstance(features[col], float)


def test_features_to_vector_order(sample_wav):
    features = extract_features(sample_wav)
    df = features_to_vector(features)
    assert list(df.columns) == FEATURE_COLUMNS
    assert df.shape == (1, len(FEATURE_COLUMNS))


def test_features_to_vector_raises_on_missing_key():
    incomplete = {"meanfreq": 0.1}
    with pytest.raises(ValueError):
        features_to_vector(incomplete)


def test_get_audio_metadata(sample_wav):
    meta = get_audio_metadata(sample_wav)
    assert meta["sample_rate"] == 16000
    assert abs(meta["duration_seconds"] - 1.5) < 0.05


def test_extract_features_raises_on_empty_audio(tmp_path):
    sr = 16000
    silent = np.zeros(int(sr * 0.05))  # too short after trimming
    path = tmp_path / "silent.wav"
    sf.write(str(path), silent.astype(np.float32), sr)
    with pytest.raises(ValueError):
        extract_features(str(path))
