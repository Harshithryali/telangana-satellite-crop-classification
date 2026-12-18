
from pathlib import Path
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets/processed/model_data"
MODEL_DIR = ROOT / "results/models"
METRIC_DIR = ROOT / "results/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
train = pd.read_csv(DATA_DIR / "train_features.csv")
val = pd.read_csv(DATA_DIR / "validation_features.csv")

# Separate features and labels
X_train = train.drop(columns=["FarmID", "Crop"])
y_train = train["Crop"]

X_val = val.drop(columns=["FarmID", "Crop"])
y_val = val["Crop"]

# Random Forest baseline
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("Training Random Forest...")

model.fit(X_train, y_train)

# Validation predictions
predictions = model.predict(X_val)

# Evaluation
accuracy = accuracy_score(y_val, predictions)

precision = precision_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_val, predictions,
    average="macro",
    zero_division=0
)

weighted_f1 = f1_score(
    y_val, predictions,
    average="weighted",
    zero_division=0
)

print("\n========== VALIDATION RESULTS ==========")
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Macro F1:    {macro_f1:.4f}")
print(f"Weighted F1: {weighted_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_val, predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
labels = sorted(y_train.unique())

cm = confusion_matrix(
    y_val, predictions,
    labels=labels
)

print(pd.DataFrame(
    cm,
    index=labels,
    columns=labels
))

# Save model
model_path = MODEL_DIR / "random_forest_baseline.joblib"
joblib.dump(model, model_path)

# Save validation metrics
metrics = {
    "model": "Random Forest",
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": macro_f1,
    "weighted_f1": weighted_f1,
    "training_farms": len(train),
    "validation_farms": len(val),
    "number_of_features": X_train.shape[1]
}

with open(
    METRIC_DIR / "random_forest_validation.json",
    "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nModel saved:", model_path)
print("Metrics saved.")
