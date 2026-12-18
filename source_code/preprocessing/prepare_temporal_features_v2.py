
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "datasets/processed/splits"
OUTPUT_DIR = ROOT / "datasets/processed/sequences_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPECTRAL_FEATURES = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI"
]

TIME_FEATURES = [
    "relative_day",
    "day_sin",
    "day_cos"
]

ALL_FEATURES = SPECTRAL_FEATURES + TIME_FEATURES

MAX_LENGTH = 74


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


# Calculate spectral normalization using training data only
feature_mean = train[SPECTRAL_FEATURES].mean()
feature_std = train[SPECTRAL_FEATURES].std()

feature_std = feature_std.replace(0, 1).fillna(1)


# Add temporal features to each farm
def add_time_features(df):
    df = df.copy()

    df["relative_day"] = 0.0
    df["day_sin"] = 0.0
    df["day_cos"] = 0.0

    for farm_id, indices in df.groupby("FarmID").groups.items():

        dates = df.loc[indices, "acquisition_date"]

        start_date = dates.min()
        end_date = dates.max()

        total_days = (end_date - start_date).total_seconds() / 86400

        if total_days > 0:
            relative_day = (
                (dates - start_date).dt.total_seconds() / 86400
            ) / total_days
        else:
            relative_day = pd.Series(
                0.0, index=indices
            )

        day_of_year = dates.dt.dayofyear

        angle = 2 * np.pi * (day_of_year - 1) / 365.25

        df.loc[indices, "relative_day"] = relative_day.to_numpy()
        df.loc[indices, "day_sin"] = np.sin(angle)
        df.loc[indices, "day_cos"] = np.cos(angle)

    return df


train = add_time_features(train)
val = add_time_features(val)
test = add_time_features(test)


# Crop mapping based on training data
crop_names = sorted(train["Crop"].unique())

label_mapping = {
    crop: index
    for index, crop in enumerate(crop_names)
}


def create_sequences(df, split_name):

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

        # Normalize only spectral features
        spectral = (
            group[SPECTRAL_FEATURES] - feature_mean
        ) / feature_std

        temporal = group[TIME_FEATURES]

        values = pd.concat(
            [spectral, temporal], axis=1
        ).to_numpy(dtype=np.float32)

        values = values[:MAX_LENGTH]

        sequence_length = len(values)

        padded = np.zeros(
            (MAX_LENGTH, len(ALL_FEATURES)),
            dtype=np.float32
        )

        padded[:sequence_length] = values

        sequences.append(padded)
        lengths.append(sequence_length)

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
        lengths=lengths,
        farm_ids=np.array(farm_ids)
    )

    print(f"\n{split_name.upper()}")
    print("Farms:", len(X))
    print("Sequence shape:", X.shape)
    print("Minimum length:", lengths.min())
    print("Maximum length:", lengths.max())

    return X


# Save configuration
config = {
    "features": ALL_FEATURES,
    "spectral_features": SPECTRAL_FEATURES,
    "time_features": TIME_FEATURES,
    "max_length": MAX_LENGTH,
    "number_of_features": len(ALL_FEATURES),
    "label_mapping": label_mapping,
    "normalization_mean": feature_mean.to_dict(),
    "normalization_std": feature_std.to_dict()
}

with open(OUTPUT_DIR / "sequence_config.json", "w") as f:
    json.dump(config, f, indent=4)


# Generate datasets
X_train = create_sequences(train, "train")
X_val = create_sequences(val, "validation")
X_test = create_sequences(test, "test")

print("\nChecking missing values:")
print("Train:", np.isnan(X_train).sum())
print("Validation:", np.isnan(X_val).sum())
print("Test:", np.isnan(X_test).sum())

print("\nTemporal dataset V2 preparation completed.")
