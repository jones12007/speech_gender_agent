# Model Documentation

## Active Trained Model
The model selected as the best classifier is a **Multi-Layer Perceptron (MLP)** pipeline (`best_model.pkl`).

## Pipeline Structure
- **Step 1**: `StandardScaler` (fits mean/std on training acoustic statistics).
- **Step 2**: `MLPClassifier` with hidden layers of `(64, 32)`.

## Model Parameters
- Saved model path: `models/best_model.pkl` (replicates `models/mlp_pipeline.pkl`)
- Input dimensions: 20 features
- Classification targets: `female` (encoded 0) and `male` (encoded 1)
