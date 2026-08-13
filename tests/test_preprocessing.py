import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from src.preprocessing import (
    load_dataset, inspect_dataset, clean_dataset, encode_labels,
    split_data, FEATURE_COLUMNS,
)

CSV_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "voice.csv")


def test_load_dataset():
    df = load_dataset(CSV_PATH)
    assert df.shape[0] > 0
    assert "label" in df.columns


def test_inspect_dataset_keys():
    df = load_dataset(CSV_PATH)
    summary = inspect_dataset(df)
    for key in ["n_rows", "n_cols", "columns", "missing_values_total",
                "duplicate_rows", "class_distribution"]:
        assert key in summary


def test_clean_dataset_removes_duplicates():
    df = load_dataset(CSV_PATH)
    cleaned = clean_dataset(df)
    assert cleaned.duplicated().sum() == 0
    assert cleaned.isnull().sum().sum() == 0


def test_clean_dataset_raises_on_missing_columns():
    df = pd.DataFrame({"foo": [1, 2, 3]})
    with pytest.raises(ValueError):
        clean_dataset(df)


def test_encode_labels():
    df = load_dataset(CSV_PATH)
    cleaned = clean_dataset(df)
    encoded, le = encode_labels(cleaned)
    assert "label_encoded" in encoded.columns
    assert set(encoded["label_encoded"].unique()) == {0, 1}
    assert set(le.classes_) == {"male", "female"}


def test_split_data_stratified():
    df = load_dataset(CSV_PATH)
    cleaned = clean_dataset(df)
    encoded, _ = encode_labels(cleaned)
    X_train, X_test, y_train, y_test = split_data(encoded, test_size=0.2)

    assert len(X_train) + len(X_test) == len(encoded)
    assert list(X_train.columns) == FEATURE_COLUMNS

    # Stratification should keep class ratios close between splits
    train_ratio = y_train.mean()
    test_ratio = y_test.mean()
    assert abs(train_ratio - test_ratio) < 0.05
