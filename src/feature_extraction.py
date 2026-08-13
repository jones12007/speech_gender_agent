"""
feature_extraction.py
----------------------
Inference-time feature extraction.

The training CSV (voice.csv) contains PRE-EXTRACTED acoustic features that
were originally computed in R using the `seewave` and `tuneR` packages.
Since our AI agent receives raw `.wav` files from users, we need a Python
(Librosa/SciPy/NumPy) implementation that computes the SAME 20 statistics,
in the SAME order, on the SAME scale (kHz), so the trained model receives
a feature vector it actually recognizes.

Why the feature order matters:
A trained ML pipeline has no concept of column names once it's fitted --
it just receives a raw numeric array. If we extract features in a
different order than the model was trained on, the model will silently
apply the "meanfreq" weight to what is actually the "sd" value, and the
prediction will be meaningless even though the code runs without error.
That's why FEATURE_COLUMNS (from preprocessing.py) is the single source
of truth for ordering, and this file returns a dict that is re-ordered
against that exact list before being handed to the model.

This is an approximation. seewave's exact spectral algorithms differ in
implementation detail from Librosa's, so values will be close but not
bit-identical to R output. This is expected and disclosed to the user
in the analysis report -- it does not change the validity of the trained
model's own train/test evaluation, which was done entirely on the
original CSV features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import librosa
from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurtosis

from .preprocessing import FEATURE_COLUMNS

MIN_FREQ_HZ = 0
MAX_FREQ_HZ = 280 * 8  # analysis band, generous upper bound for FFT bins we consider


def _spectral_stats(y: np.ndarray, sr: int) -> dict:
    """
    Compute frequency-domain statistics from the full-signal magnitude
    spectrum: meanfreq, sd, median, Q25, Q75, IQR, skew, kurt, sp.ent,
    sfm, mode, centroid. All frequency values are returned in kHz to
    match the original dataset's units.
    """
    # Magnitude spectrum of the whole clip
    spec = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), d=1.0 / sr)  # Hz

    # Restrict to a plausible human voice analysis band, same spirit as
    # the original seewave analysis (0-280 Hz fundamental band with
    # harmonics considered up to a wider spectral range).
    mask = freqs <= 8000  # keep it broad; spectral shape is what matters
    freqs = freqs[mask]
    spec = spec[mask]

    amp = spec / (np.sum(spec) + 1e-12)  # normalize into a probability-like weighting
    freqs_khz = freqs / 1000.0

    meanfreq = float(np.sum(freqs_khz * amp))
    sd = float(np.sqrt(np.sum(amp * (freqs_khz - meanfreq) ** 2)))

    # Weighted median / quartiles via cumulative distribution
    cumsum = np.cumsum(amp)
    median = float(np.interp(0.50, cumsum, freqs_khz))
    q25 = float(np.interp(0.25, cumsum, freqs_khz))
    q75 = float(np.interp(0.75, cumsum, freqs_khz))
    iqr = q75 - q25

    # Weighted skewness / kurtosis of the spectral distribution
    # Resample the spectrum into a pseudo-sample for scipy's skew/kurt
    # by repeating frequency bins proportionally to their amplitude weight.
    weights = amp / (amp.sum() + 1e-12)
    sk = float(np.sum(weights * ((freqs_khz - meanfreq) / (sd + 1e-12)) ** 3))
    kt = float(np.sum(weights * ((freqs_khz - meanfreq) / (sd + 1e-12)) ** 4) - 3)

    # Spectral entropy (Shannon entropy of normalized spectrum, 0-1 scaled)
    psd = amp + 1e-12
    entropy = -np.sum(psd * np.log(psd))
    sp_ent = float(entropy / np.log(len(psd)))

    # Spectral flatness (geometric mean / arithmetic mean of the spectrum)
    sfm = float(librosa.feature.spectral_flatness(y=y).mean())

    mode_freq = float(freqs_khz[np.argmax(spec)])
    centroid = meanfreq  # by construction, identical computation to meanfreq

    return {
        "meanfreq": meanfreq, "sd": sd, "median": median, "Q25": q25, "Q75": q75,
        "IQR": iqr, "skew": sk, "kurt": kt, "sp.ent": sp_ent, "sfm": sfm,
        "mode": mode_freq, "centroid": centroid,
    }


def _fundamental_freq_stats(y: np.ndarray, sr: int) -> dict:
    """
    meanfun, minfun, maxfun: statistics of the fundamental frequency (f0)
    contour, tracked frame-by-frame with Librosa's pYIN pitch tracker,
    restricted to a plausible human voice range.
    """
    f0, voiced_flag, _ = librosa.pyin(
        y, fmin=50, fmax=400, sr=sr, frame_length=2048
    )
    f0 = f0[~np.isnan(f0)]
    if len(f0) == 0:
        return {"meanfun": 0.0, "minfun": 0.0, "maxfun": 0.0}

    f0_khz = f0 / 1000.0
    return {
        "meanfun": float(np.mean(f0_khz)),
        "minfun": float(np.min(f0_khz)),
        "maxfun": float(np.max(f0_khz)),
    }


def _dominant_freq_stats(y: np.ndarray, sr: int) -> dict:
    """
    meandom, mindom, maxdom, dfrange, modindx: statistics of the dominant
    (peak-energy) frequency per short-time frame.
    """
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    dom_per_frame = freqs[np.argmax(S, axis=0)] / 1000.0  # kHz
    dom_per_frame = dom_per_frame[dom_per_frame > 0]

    if len(dom_per_frame) == 0:
        return {"meandom": 0.0, "mindom": 0.0, "maxdom": 0.0, "dfrange": 0.0, "modindx": 0.0}

    meandom = float(np.mean(dom_per_frame))
    mindom = float(np.min(dom_per_frame))
    maxdom = float(np.max(dom_per_frame))
    dfrange = maxdom - mindom

    if len(dom_per_frame) > 1 and dfrange > 0:
        modindx = float(np.sum(np.abs(np.diff(dom_per_frame))) / dfrange)
    else:
        modindx = 0.0

    return {
        "meandom": meandom, "mindom": mindom, "maxdom": maxdom,
        "dfrange": dfrange, "modindx": modindx,
    }


def extract_features(wav_path: str) -> dict:
    """
    Load a .wav file and compute all 20 acoustic features used by the
    trained model. Returns a plain dict keyed by feature name.
    """
    y, sr = librosa.load(wav_path, sr=None, mono=True)

    if y is None or len(y) == 0:
        raise ValueError("Audio file is empty or could not be decoded.")

    # Trim leading/trailing silence so silent padding doesn't dominate
    # the spectral statistics.
    y, _ = librosa.effects.trim(y, top_db=30)
    if len(y) < sr * 0.1:
        raise ValueError("Audio is too short after trimming silence (<0.1s of speech detected).")

    features = {}
    features.update(_spectral_stats(y, sr))
    features.update(_fundamental_freq_stats(y, sr))
    features.update(_dominant_freq_stats(y, sr))

    return features


def features_to_vector(features: dict) -> np.ndarray:
    """
    Re-order a feature dict into the exact FEATURE_COLUMNS order the
    model was trained on. This is the critical alignment step between
    training-time and inference-time preprocessing.
    """
    missing = [c for c in FEATURE_COLUMNS if c not in features]
    if missing:
        raise ValueError(f"Feature extraction did not produce required columns: {missing}")
    # Returned as a DataFrame (not a bare ndarray) so the fitted
    # StandardScaler inside the pipeline sees the same column names it
    # was trained on, avoiding sklearn's "missing feature names" warning
    # and keeping column alignment explicit rather than positional.
    return pd.DataFrame([[features[c] for c in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def get_audio_metadata(wav_path: str) -> dict:
    """Basic input info shown in the analysis report (duration, sample rate)."""
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration = float(len(y) / sr)
    return {"sample_rate": int(sr), "duration_seconds": round(duration, 3)}
