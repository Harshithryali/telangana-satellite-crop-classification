
from pathlib import Path
import json
import random
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pack_padded_sequence

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "datasets/processed/sequences"
MODEL_DIR = ROOT / "results/models"
METRIC_DIR = ROOT / "results/metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
METRIC_DIR.mkdir(parents=True, exist_ok=True)

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

# Load preprocessing configuration
with open(DATA_DIR / "sequence_config.json") as f:
    config = json.load(f)

NUM_FEATURES = config["number_of_features"]
NUM_CLASSES = len(config["label_mapping"])
CLASS_NAMES = list(config["label_mapping"].keys())

# Dataset
class FarmDataset(Dataset):
    def __init__(self, file_path):
        data = np.load(file_path)

        self.X = torch.tensor(data["X"], dtype=torch.float32)
        self.y = torch.tensor(data["y"], dtype=torch.long)
        self.lengths = torch.tensor(
            data["lengths"], dtype=torch.long
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return (
            self.X[index],
            self.lengths[index],
            self.y[index]
        )


train_dataset = FarmDataset(
    DATA_DIR / "train_sequences.npz"
)

val_dataset = FarmDataset(
    DATA_DIR / "validation_sequences.npz"
)

train_loader = DataLoader(
    train_dataset,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=16,
    shuffle=False
)


# GRU model
class TemporalGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.dropout = nn.Dropout(0.3)

        self.classifier = nn.Linear(
            hidden_size * 2,
            num_classes
        )

    def forward(self, x, lengths):
        packed = pack_padded_sequence(
            x,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False
        )

        _, hidden = self.gru(packed)

        # Combine forward and backward final hidden states
        representation = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        representation = self.dropout(representation)

        return self.classifier(representation)


model = TemporalGRU(
    input_size=NUM_FEATURES,
    hidden_size=32,
    num_classes=NUM_CLASSES
).to(DEVICE)

# Class weights from training labels only
class_counts = np.bincount(
    train_dataset.y.numpy(),
    minlength=NUM_CLASSES
)

class_weights = len(train_dataset) / (
    NUM_CLASSES * class_counts
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
)

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=0.001,
    weight_decay=0.01
)


# Evaluation function
def evaluate(loader):
    model.eval()

    actual = []
    predicted = []

    total_loss = 0.0

    with torch.no_grad():
        for X, lengths, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            outputs = model(X, lengths)

            loss = criterion(outputs, y)
            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            actual.extend(y.cpu().numpy())
            predicted.extend(predictions.cpu().numpy())

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(loader),
        accuracy,
        macro_f1,
        actual,
        predicted
    )


# Training
EPOCHS = 100
PATIENCE = 15

best_f1 = -1
best_epoch = 0
epochs_without_improvement = 0
best_state = None

print("Training GRU on:", DEVICE)
print("Training farms:", len(train_dataset))
print("Validation farms:", len(val_dataset))

for epoch in range(1, EPOCHS + 1):

    model.train()
    train_loss = 0.0

    for X, lengths, y in train_loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(X, lengths)
        loss = criterion(outputs, y)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)

    val_loss, val_accuracy, val_f1, _, _ = evaluate(
        val_loader
    )

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f} | "
        f"Val Macro F1: {val_f1:.4f}"
    )

    if val_f1 > best_f1:
        best_f1 = val_f1
        best_epoch = epoch
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# Restore best validation model
if best_state is None:
    raise RuntimeError("Training did not produce a valid model.")

model.load_state_dict(best_state)

val_loss, accuracy, macro_f1, actual, predicted = evaluate(
    val_loader
)

precision = precision_score(
    actual, predicted,
    average="macro",
    zero_division=0
)

recall = recall_score(
    actual, predicted,
    average="macro",
    zero_division=0
)

print("\n========== BEST GRU VALIDATION RESULTS ==========")
print("Best epoch:", best_epoch)
print(f"Accuracy:    {accuracy:.4f}")
print(f"Precision:   {precision:.4f}")
print(f"Recall:      {recall:.4f}")
print(f"Macro F1:    {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    actual,
    predicted,
    labels=list(range(NUM_CLASSES)),
    target_names=CLASS_NAMES,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    actual,
    predicted,
    labels=list(range(NUM_CLASSES))
))

# Save best model
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_size": NUM_FEATURES,
        "hidden_size": 32,
        "num_classes": NUM_CLASSES,
        "label_mapping": config["label_mapping"]
    },
    MODEL_DIR / "gru_temporal_baseline.pth"
)

# Save validation metrics
metrics = {
    "model": "Bidirectional GRU",
    "best_epoch": best_epoch,
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1": macro_f1
}

with open(
    METRIC_DIR / "gru_validation.json", "w"
) as f:
    json.dump(metrics, f, indent=4)

print("\nGRU model and validation metrics saved.")
