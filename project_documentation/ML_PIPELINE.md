# Machine Learning Pipeline

The ML pipeline is built to ensure identical training-time and inference-time behavior.

## Acoustic Feature Extraction
We extract exactly 20 features from raw audio:
- **Mean frequency** (`meanfreq`), **Standard Deviation** (`sd`), **Median** (`median`), quartiles (`Q25`, `Q75`, `IQR`), skewness (`skew`), kurtosis (`kurt`).
- **Spectral Entropy** (`sp.ent`) and **Spectral Flatness** (`sfm`).
- **Mode** (`mode`) and **Centroid** (`centroid`).
- **Fundamental Frequency** (`meanfun`, `minfun`, `maxfun`) tracked frame-by-frame via Librosa's pYIN pitch tracker.
- **Dominant Frequency** (`meandom`, `mindom`, `maxdom`, `dfrange`, `modindx`) tracked via Short-Time Fourier Transform peak-energy bin tracing.

## Inference Pipeline
1. Audio is loaded at its native rate or resampled.
2. Features are extracted in a Python dictionary.
3. The dictionary is converted to a Pandas DataFrame in the exact sequence specified by `FEATURE_COLUMNS` in `preprocessing.py`.
4. The dataframe is passed to `StandardScaler` (pre-fitted during training).
5. The scaled vector is evaluated by the `MLPClassifier` to return probabilities and predictions.
