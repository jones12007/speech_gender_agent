# Data Documentation

## Reference Dataset
The original ML models were trained on `data/voice.csv`.

## Dataset Statistics
- **Total Records**: 3,168 rows (after cleaning)
- **Features**: 20 acoustic dimensions
- **Class Labels**: balanced 50/50 split of `female` and `male` entries.

## Feature Columns
Includes mean frequency (`meanfreq`), standard deviation (`sd`), median (`median`), quartiles, skewness, kurtosis, spectral entropy, spectral flatness, modal frequency, spectral centroid, average fundamental frequency (`meanfun`), minimum and maximum pitch, dominant frequency parameters (`meandom`, `mindom`, `maxdom`), frequency range (`dfrange`), and modulation index (`modindx`).
