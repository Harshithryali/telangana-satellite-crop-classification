
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets/processed/model_data"
OUTPUT_DIR = ROOT / "results/metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Combine training and validation data only
train = pd.read_csv(DATA_DIR / "train_features.csv")
val = pd.read_csv(DATA_DIR / "validation_features.csv")

data = pd.concat([train, val], ignore_index=True)

X = data.drop(columns=["FarmID", "Crop"])
y = data["Crop"]

print("Development farms:", len(data))
print("\nCrop distribution:")
print(y.value_counts())

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X, y), start=1):

    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)
    macro_f1 = f1_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "fold": fold,
        "accuracy": accuracy,
        "macro_f1": macro_f1
    })

    print(
        f"Fold {fold}: "
        f"Accuracy={accuracy:.4f}, "
        f"Macro F1={macro_f1:.4f}"
    )

results_df = pd.DataFrame(results)

print("\n========== 5-FOLD CV RESULTS ==========")
print(f"Mean Accuracy: {results_df['accuracy'].mean():.4f}")
print(f"Std Accuracy:  {results_df['accuracy'].std():.4f}")
print(f"Mean Macro F1: {results_df['macro_f1'].mean():.4f}")
print(f"Std Macro F1:  {results_df['macro_f1'].std():.4f}")

results_df.to_csv(
    OUTPUT_DIR / "random_forest_5fold_cv.csv",
    index=False
)

print("\nResults saved.")
