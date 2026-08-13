"""
train_models.py
----------------
Trains 5 classical ML models on the voice-gender acoustic feature dataset,
evaluates each with Accuracy / Precision / Recall / F1 / Confusion Matrix,
and saves:
  - each trained pipeline (scaler + model) to models/*.pkl
  - the label encoder and feature name list to models/*.pkl
  - the single best pipeline (by F1-score) to models/best_model.pkl
  - a comparison table to reports/model_comparison.csv
  - a confusion matrix figure per model to reports/figures/

Why each model is included:
- Random Forest: a strong, low-effort baseline for tabular data; robust
  to feature scale and gives free feature-importance scores.
- XGBoost: gradient-boosted trees, typically the strongest classical
  model on small/medium tabular datasets like this one.
- SVM (RBF kernel): finds a maximum-margin boundary; often very effective
  on this specific dataset because the male/female acoustic feature
  clusters are fairly separable but non-linearly so.
- KNN: a simple distance-based baseline; useful to confirm the classes
  are well separated in feature space (KNN does surprisingly well here).
- MLP (neural network): a small feed-forward network, representing the
  "deep learning on tabular features" end of the spectrum without the
  complexity of a full CNN pipeline.

Why Pipelines: bundling StandardScaler + the classifier into one
scikit-learn Pipeline object means the SAME fitted scaler is
automatically applied at inference time -- there's no way to
accidentally forget to scale new data, or to scale it with different
parameters than what was learned on the training set.
"""

from __future__ import annotations

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preprocessing import run_preprocessing_pipeline, FEATURE_COLUMNS

MODELS_DIR = "models"
REPORTS_DIR = "reports"
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")


def build_model_pipelines(random_state: int = 42) -> dict:
    """
    Each entry is a full scikit-learn Pipeline: StandardScaler -> Classifier.
    Hyperparameters are reasonable defaults, kept modest so training stays
    fast; GridSearchCV tuning is left as an optional follow-up (see README).
    """
    pipelines = {
        "random_forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=None, random_state=random_state, n_jobs=-1
            )),
        ]),
        "xgboost": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.1,
                eval_metric="logloss", random_state=random_state, n_jobs=-1
            )),
        ]),
        "svm": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True, random_state=random_state)),
        ]),
        "knn": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=7)),
        ]),
        "mlp": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32), max_iter=1000, random_state=random_state
            )),
        ]),
    }
    return pipelines


def evaluate_model(name, pipeline, X_test, y_test, class_names):
    y_pred = pipeline.predict(X_test)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
    }

    cm = confusion_matrix(y_test, y_pred)

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.figure(figsize=(4.5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, f"confusion_matrix_{name}.png"), dpi=120)
    plt.close()

    report_text = classification_report(y_test, y_pred, target_names=class_names)
    print(f"\n--- {name} ---")
    print(report_text)

    return metrics


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    data = run_preprocessing_pipeline("data/voice.csv")
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    label_encoder = data["label_encoder"]
    class_names = list(label_encoder.classes_)

    print(f"Classes (index order): {class_names}")

    pipelines = build_model_pipelines()
    results = []

    for name, pipeline in pipelines.items():
        print(f"\nTraining {name} ...")
        pipeline.fit(X_train, y_train)
        joblib.dump(pipeline, os.path.join(MODELS_DIR, f"{name}_pipeline.pkl"))
        metrics = evaluate_model(name, pipeline, X_test, y_test, class_names)
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("f1_score", ascending=False).reset_index(drop=True)
    results_df.to_csv(os.path.join(REPORTS_DIR, "model_comparison.csv"), index=False)

    print("\n=== MODEL COMPARISON (sorted by F1-score) ===")
    print(results_df.to_string(index=False))

    # Select best model by F1-score (balances precision/recall, appropriate
    # for a task where both false-male and false-female errors matter
    # equally and the classes are balanced but we don't want to just chase
    # accuracy, which can hide asymmetric error types).
    best_name = results_df.iloc[0]["model"]
    best_pipeline = pipelines[best_name]
    joblib.dump(best_pipeline, os.path.join(MODELS_DIR, "best_model.pkl"))
    print(f"\nBest model selected: {best_name} (F1={results_df.iloc[0]['f1_score']:.4f})")

    joblib.dump(label_encoder, os.path.join(MODELS_DIR, "label_encoder.pkl"))
    joblib.dump(FEATURE_COLUMNS, os.path.join(MODELS_DIR, "feature_names.pkl"))

    with open(os.path.join(MODELS_DIR, "best_model_name.json"), "w") as f:
        json.dump({"best_model": best_name}, f)

    # Feature importance for tree-based models
    if best_name in ("random_forest", "xgboost"):
        clf = best_pipeline.named_steps["clf"]
        importances = clf.feature_importances_
        fi_df = pd.DataFrame({
            "feature": FEATURE_COLUMNS, "importance": importances
        }).sort_values("importance", ascending=False)
        fi_df.to_csv(os.path.join(REPORTS_DIR, "feature_importance.csv"), index=False)

        plt.figure(figsize=(7, 6))
        sns.barplot(data=fi_df, x="importance", y="feature", color="steelblue")
        plt.title(f"Feature Importance - {best_name}")
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_DIR, "feature_importance.png"), dpi=120)
        plt.close()
        print("\nTop 5 most important features:")
        print(fi_df.head(5).to_string(index=False))

    print("\nDone. Models saved to models/, comparison + figures saved to reports/.")


if __name__ == "__main__":
    main()
