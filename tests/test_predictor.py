import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import soundfile as sf
import pytest

from src.predictor import predict_from_wav, load_artifacts, ModelNotFoundError, PredictionResult
from src.database import init_db, log_prediction, get_all_logs, clear_logs, DB_PATH


@pytest.fixture
def sample_wav(tmp_path):
    sr = 16000
    t = np.linspace(0, 1.5, int(sr * 1.5))
    y = 0.5 * np.sin(2 * np.pi * 150 * t) + 0.1 * np.sin(2 * np.pi * 300 * t)
    path = tmp_path / "sample.wav"
    sf.write(str(path), y.astype(np.float32), sr)
    return str(path)


def test_load_artifacts_succeeds_when_trained():
    # Assumes `python src/train_models.py` has already been run.
    pipeline, label_encoder, model_name = load_artifacts()
    assert pipeline is not None
    assert set(label_encoder.classes_) == {"male", "female"}
    assert isinstance(model_name, str)


def test_predict_from_wav_returns_valid_result(sample_wav):
    result = predict_from_wav(sample_wav)
    assert isinstance(result, PredictionResult)
    assert result.predicted_class in ("male", "female")
    if result.confidence is not None:
        assert 0.0 <= result.confidence <= 1.0


def test_database_logging_roundtrip(tmp_path, monkeypatch):
    # Use a scratch DB so this test doesn't pollute the real logs.
    import src.database as db_module
    scratch_db = str(tmp_path / "scratch.db")
    monkeypatch.setattr(db_module, "DB_PATH", scratch_db)

    db_module.init_db()
    db_module.log_prediction("test.wav", "mlp", "male", 0.95, 2.0)
    logs = db_module.get_all_logs()

    assert len(logs) == 1
    assert logs[0]["filename"] == "test.wav"
    assert logs[0]["predicted_class"] == "male"

    db_module.clear_logs()
    assert db_module.get_all_logs() == []
