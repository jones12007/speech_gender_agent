"""
preprocessing.py
-----------------
Handles everything related to loading and cleaning the raw dataset
BEFORE it reaches any model.

Why this file exists on its own:
Training-time preprocessing (this file) and inference-time preprocessing
(feature_extraction.py) must produce the *same* columns, in the *same*
order, on the *same* scale. Keeping this logic in one place means both
train_models.py and predictor.py can import it and stay in sync -- if we
duplicated this logic in two places, they could quietly drift apart and
the model would silently receive garbled feature vectors at inference time.

This module never fits a scaler on the full dataset before splitting.
Scaling parameters (mean/std) are learned from the TRAIN split only,
inside a scikit-learn Pipeline, and then applied to the test split /
future inference data. That is the only way to avoid data leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# The exact feature order the whole project is built around.
# feature_extraction.py (inference-time) MUST produce a vector in this
# same order, or the trained model will misinterpret every input.
FEATURE_COLUMNS = [
    "meanfreq", "sd", "median", "Q25", "Q75", "IQR", "skew", "kurt",
    "sp.ent", "sfm", "mode", "centroid", "meanfun", "minfun", "maxfun",
    "meandom", "mindom", "maxdom", "dfrange", "modindx",
]

TARGET_COLUMN = "label"


def load_dataset(path: str) -> pd.DataFrame:
    """Load the raw CSV from disk."""
    df = pd.read_csv(path)
    return df


def inspect_dataset(df: pd.DataFrame) -> dict:
    """
    Return a dictionary summarizing the dataset's structure.
    Used for the EDA step and for sanity-checking that the CSV we
    loaded still matches what the rest of the pipeline expects.
    """
    summary = {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values_total": int(df.isnull().sum().sum()),
        "missing_values_per_column": df.isnull().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "class_distribution": (
            df[TARGET_COLUMN].value_counts().to_dict()
            if TARGET_COLUMN in df.columns else None
        ),
    }
    return summary


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows and any rows with missing values in the
    columns the model actually depends on. Does NOT scale or encode --
    that happens later, and only on the train split.
    """
    df = df.copy()

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns: {missing_cols}. "
            "Do not assume the schema -- re-run inspect_dataset() and "
            "update FEATURE_COLUMNS if the source dataset has changed."
        )

    before = len(df)
    df = df.drop_duplicates()
    after_dedup = len(df)

    df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])
    after_dropna = len(df)

    print(f"[preprocessing] rows before cleaning: {before}")
    print(f"[preprocessing] rows after dedup:      {after_dedup} (removed {before - after_dedup})")
    print(f"[preprocessing] rows after dropna:      {after_dropna} (removed {after_dedup - after_dropna})")

    return df.reset_index(drop=True)


def encode_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Encode the string target ('male'/'female') into integers.
    Returns the dataframe with an added 'label_encoded' column, and the
    fitted LabelEncoder itself (must be saved and reused at inference time
    so that '0'/'1' always map back to the same class names).
    """
    le = LabelEncoder()
    df = df.copy()
    df["label_encoded"] = le.fit_transform(df[TARGET_COLUMN])
    return df, le


def split_data(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split. Stratification matters here because we
    want the train and test sets to preserve the same male/female ratio
    as the full dataset (it happens to be a 50/50 dataset, but the split
    logic should not assume that will always be true).

    Splitting BEFORE any scaling is what prevents data leakage --
    scaling parameters computed here would otherwise "peek" at the test set.
    """
    X = df[FEATURE_COLUMNS]
    y = df["label_encoded"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test


def run_preprocessing_pipeline(csv_path: str):
    """
    Convenience function that runs the full training-time preprocessing
    flow end to end. Returns everything downstream code needs.
    """
    df_raw = load_dataset(csv_path)
    summary = inspect_dataset(df_raw)
    df_clean = clean_dataset(df_raw)
    df_encoded, label_encoder = encode_labels(df_clean)
    X_train, X_test, y_train, y_test = split_data(df_encoded)

    return {
        "summary": summary,
        "df_clean": df_encoded,
        "label_encoder": label_encoder,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


if __name__ == "__main__":
    result = run_preprocessing_pipeline("data/voice.csv")
    print("\n=== DATASET SUMMARY ===")
    for k, v in result["summary"].items():
        print(f"{k}: {v}")
    print(f"\nTrain size: {result['X_train'].shape}")
    print(f"Test size:  {result['X_test'].shape}")
    print(f"Classes: {list(result['label_encoder'].classes_)}")
