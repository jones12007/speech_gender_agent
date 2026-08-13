"""
report_generator.py
--------------------
Turns a raw PredictionResult into a human-readable analysis report
(Markdown string), used both in the Streamlit UI and for anything that
needs a plain-text summary (e.g. exporting or logging).

Deliberately cautious wording throughout: the report explains this is a
statistical pattern-match against a labeled training set, not a
biological or identity determination.
"""

from __future__ import annotations

# A short, plain-language description of each feature, shown next to
# its value so the report is understandable rather than just a wall of
# numbers.
FEATURE_DESCRIPTIONS = {
    "meanfreq": "Mean frequency of the voice spectrum (kHz)",
    "sd": "Standard deviation of frequency (kHz)",
    "median": "Median frequency (kHz)",
    "Q25": "First frequency quartile (kHz)",
    "Q75": "Third frequency quartile (kHz)",
    "IQR": "Interquartile frequency range (kHz)",
    "skew": "Skewness of the spectral distribution",
    "kurt": "Kurtosis of the spectral distribution",
    "sp.ent": "Spectral entropy (0-1, higher = noisier/flatter spectrum)",
    "sfm": "Spectral flatness measure",
    "mode": "Modal (most energetic) frequency (kHz)",
    "centroid": "Spectral centroid (kHz)",
    "meanfun": "Mean fundamental frequency / pitch (kHz)",
    "minfun": "Minimum fundamental frequency (kHz)",
    "maxfun": "Maximum fundamental frequency (kHz)",
    "meandom": "Mean dominant frequency across frames (kHz)",
    "mindom": "Minimum dominant frequency (kHz)",
    "maxdom": "Maximum dominant frequency (kHz)",
    "dfrange": "Range of dominant frequency (kHz)",
    "modindx": "Modulation index of dominant frequency",
}

# The features most consistently found (in this dataset and the wider
# literature on it) to differ between the two training classes -- shown
# first in the report for readability.
HEADLINE_FEATURES = ["meanfun", "IQR", "Q25", "sd", "meanfreq"]


def generate_report(result, filename: str) -> str:
    feats = result.features
    meta = result.audio_metadata

    headline_lines = []
    for key in HEADLINE_FEATURES:
        if key in feats:
            headline_lines.append(f"- **{key}** ({FEATURE_DESCRIPTIONS.get(key, '')}): {feats[key]:.5f}")

    other_lines = []
    for key, val in feats.items():
        if key not in HEADLINE_FEATURES:
            other_lines.append(f"- {key} ({FEATURE_DESCRIPTIONS.get(key, '')}): {val:.5f}")

    confidence_line = (
        f"{result.confidence * 100:.1f}%" if result.confidence is not None else "Not available for this model"
    )

    proba_lines = ""
    if result.probabilities:
        proba_lines = "\n".join(
            f"- {cls}: {p * 100:.1f}%" for cls, p in result.probabilities.items()
        )

    report = f"""
## Analysis Report

### Input Information
- **File name:** {filename}
- **Duration:** {meta['duration_seconds']} seconds
- **Sample rate:** {meta['sample_rate']} Hz

### Model Result
- **Predicted class:** {result.predicted_class}
- **Confidence:** {confidence_line}
- **Model used:** {result.model_name}

{"### Class Probabilities" if proba_lines else ""}
{proba_lines}

### Key Extracted Acoustic Features
{chr(10).join(headline_lines)}

<details>
<summary>All extracted features</summary>

{chr(10).join(other_lines)}

</details>

### Interpretation
The model classified this recording as **{result.predicted_class}** based on acoustic
feature patterns learned from the training dataset, using statistical
regularities in pitch, spectral shape, and frequency distribution.

### Limitations
This is a machine-learning classification based on acoustic characteristics
and dataset labels. It is probabilistic and may be incorrect. It should
not be interpreted as determining a person's biological sex or gender
identity with certainty. Background noise, microphone quality, and
recording length can all affect the extracted features and therefore the
prediction.
"""
    return report.strip()
