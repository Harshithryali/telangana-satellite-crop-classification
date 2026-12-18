
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "datasets/processed/splits"
OUTPUT_DIR = ROOT / "datasets/processed/sequences"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI"
]

MAX_LENGTH = 74

# Load chronological farm observations
def load_data(name):
    df = pd.read_csv(SPLIT_DIR / f"{name}.csv")
    df["acquisition_date"] = pd.to_datetime(
        df["acquisition_date"]
    )
    return df.sort_values(
        ["FarmID", "acquisition_date"]
    ).reset_index(drop=True)


train = load_data("train")
val = load_data("validation")
test = load_data("test")

# Calculate normalization statistics from training data only
mean = train[FEATURES].mean()
std = train[FEATURES].std().replace(0, 1).fillna(1)

def create_sequences(df, split_name, label_mapping):
    sequences = []
    labels = []
    farm_ids = []
    lengths = []

    for farm_id, group in df.groupby("FarmID", sort=False):
        group = group.sort_values("acquisition_date")

        crop_values = group["Crop"].unique()

        if len(crop_values) != 1:
            raise ValueError(
                f"Farm {farm_id} has multiple crop labels"
            )

        values = group[FEATURES].to_numpy(dtype=np.float32)

        # Normalize using training statistics
        values = (values - mean.to_numpy()) / std.to_numpy()

        # Keep the earliest 74 chronological observations
        values = values[:MAX_LENGTH]

        sequence_length = len(values)
        lengths.append(sequence_length)

        # Zero padding
        padded = np.zeros(
            (MAX_LENGTH, len(FEATURES)),
            dtype=np.float32
        )

        padded[:sequence_length] = values

        sequences.append(padded)

        crop = crop_values[0]
        labels.append(label_mapping[crop])
        farm_ids.append(farm_id)

    X = np.stack(sequences)
    y = np.array(labels, dtype=np.int64)
    lengths = np.array(lengths, dtype=np.int64)

    np.savez_compressed(
        OUTPUT_DIR / f"{split_name}_sequences.npz",
        X=X,
        y=y,
        farm_ids=np.array(farm_ids),
        lengths=lengths
    )

    print(f"\n{split_name.upper()} DATA")
    print("Farms:", len(X))
    print("Sequence shape:", X.shape)
    print("Label shape:", y.shape)
    print("Minimum sequence length:", lengths.min())
    print("Maximum sequence length:", lengths.max())

    return X, y


# Create consistent crop-label mapping
crop_names = sorted(train["Crop"].unique())

label_mapping = {
    crop: index for index, crop in enumerate(crop_names)
}

# Verify validation and test contain the same crop classes
for name, df in [("validation", val), ("test", test)]:
    unknown = set(df["Crop"].unique()) - set(label_mapping)
    if unknown:
        raise ValueError(f"Unknown crop labels in {name}: {unknown}")

# Save preprocessing configuration
config = {
    "features": FEATURES,
    "max_length": MAX_LENGTH,
    "number_of_features": len(FEATURES),
    "label_mapping": label_mapping,
    "normalization_mean": mean.to_dict(),
    "normalization_std": std.to_dict()
}

with open(OUTPUT_DIR / "sequence_config.json", "w") as f:
    json.dump(config, f, indent=4)

# Prepare all three datasets
create_sequences(train, "train", label_mapping)
create_sequences(val, "validation", label_mapping)
create_sequences(test, "test", label_mapping)

print("\nTemporal sequence preparation completed.")
