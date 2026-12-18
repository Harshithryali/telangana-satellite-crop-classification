
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "results" / "models" / "final_gru_v2.pth"

CONFIG_PATH = (
    ROOT / "results" / "configs" / "final_preprocessing_config.json"
)

DEVICE = torch.device("cpu")


# --------------------------------------------------
# LOAD PREPROCESSING CONFIGURATION
# --------------------------------------------------

with open(CONFIG_PATH, "r") as file:
    CONFIG = json.load(file)

FEATURES = CONFIG["features"]
SPECTRAL_FEATURES = CONFIG["spectral_features"]
MAX_LENGTH = CONFIG["max_length"]

MEAN = CONFIG["normalization_mean"]
STD = CONFIG["normalization_std"]

LABEL_MAPPING = CONFIG["label_mapping"]

INDEX_TO_LABEL = {
    index: label
    for label, index in LABEL_MAPPING.items()
}


# --------------------------------------------------
# GRU MODEL ARCHITECTURE
# --------------------------------------------------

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

        representation = torch.cat(
            (hidden[-2], hidden[-1]),
            dim=1
        )

        representation = self.dropout(representation)

        return self.classifier(representation)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

CHECKPOINT = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

model = TemporalGRU(
    input_size=CHECKPOINT["input_size"],
    hidden_size=CHECKPOINT["hidden_size"],
    num_classes=CHECKPOINT["num_classes"]
)

model.load_state_dict(CHECKPOINT["model_state_dict"])

model.to(DEVICE)
model.eval()


# --------------------------------------------------
# TEMPORAL FEATURE ENGINEERING
# --------------------------------------------------

def add_temporal_features(df):

    df = df.copy()

    df["acquisition_date"] = pd.to_datetime(
        df["acquisition_date"],
        errors="coerce"
    )

    if df["acquisition_date"].isna().any():
        raise ValueError("Invalid acquisition dates found.")

    df = df.sort_values("acquisition_date").reset_index(drop=True)

    dates = df["acquisition_date"]

    start_date = dates.min()
    end_date = dates.max()

    total_days = (
        end_date - start_date
    ).total_seconds() / 86400

    if total_days > 0:

        df["relative_day"] = (
            (dates - start_date).dt.total_seconds() / 86400
        ) / total_days

    else:
        df["relative_day"] = 0.0

    day_of_year = dates.dt.dayofyear

    angle = 2 * np.pi * (day_of_year - 1) / 365.25

    df["day_sin"] = np.sin(angle)
    df["day_cos"] = np.cos(angle)

    return df


# --------------------------------------------------
# PREPARE FARM SEQUENCE
# --------------------------------------------------

def prepare_sequence(farm_df):

    missing = [
        feature
        for feature in SPECTRAL_FEATURES
        if feature not in farm_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    df = add_temporal_features(farm_df)

    df[SPECTRAL_FEATURES] = df[
        SPECTRAL_FEATURES
    ].apply(pd.to_numeric, errors="coerce")

    if df[SPECTRAL_FEATURES].isna().any().any():
        raise ValueError(
            "Missing or non-numeric spectral values found."
        )

    # Normalize spectral features using training statistics
    for feature in SPECTRAL_FEATURES:

        std = STD[feature]

        if not np.isfinite(std) or std <= 0:
            raise ValueError(
                f"Invalid normalization standard deviation: {feature}"
            )

        df[feature] = (
            df[feature] - MEAN[feature]
        ) / std

    # Preserve training feature order
    values = df[FEATURES].to_numpy(
        dtype=np.float32
    )

    # Match training sequence truncation
    values = values[:MAX_LENGTH]

    sequence_length = len(values)

    if sequence_length == 0:
        raise ValueError("No observations available.")

    padded = np.zeros(
        (MAX_LENGTH, len(FEATURES)),
        dtype=np.float32
    )

    padded[:sequence_length] = values

    if not np.isfinite(padded).all():
        raise ValueError("Non-finite sequence values found.")

    return (
        torch.tensor(
            padded,
            dtype=torch.float32
        ).unsqueeze(0),
        torch.tensor(
            [sequence_length],
            dtype=torch.long
        )
    )


# --------------------------------------------------
# PREDICT CROP TYPE
# --------------------------------------------------

def predict_crop(farm_df):

    X, lengths = prepare_sequence(farm_df)

    model.eval()

    with torch.no_grad():

        logits = model(X.to(DEVICE), lengths)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

    predicted_index = int(
        torch.argmax(probabilities).item()
    )

    predicted_crop = INDEX_TO_LABEL[predicted_index]

    confidence = float(
        probabilities[predicted_index].item()
    )

    class_probabilities = {
        INDEX_TO_LABEL[index]: float(probabilities[index].item())
        for index in range(len(INDEX_TO_LABEL))
    }

    return {
        "predicted_crop": predicted_crop,
        "confidence": confidence,
        "probabilities": class_probabilities
    }
