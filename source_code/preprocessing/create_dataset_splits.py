
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "datasets/processed/temporal/"
    "telangana_temporal_sorted.csv"
)

OUTPUT_DIR = ROOT / "datasets/processed/splits"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# 1. Load observations
df = pd.read_csv(INPUT)

# 2. Get unique farms and their crop labels
farms = df[["FarmID", "Crop"]].drop_duplicates()

assert farms["FarmID"].is_unique
assert farms.groupby("FarmID")["Crop"].nunique().max() == 1

# 3. Stratified splitting using pandas only
train_parts = []
val_parts = []
test_parts = []

for crop, group in farms.groupby("Crop"):

    group = group.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    n = len(group)

    n_train = int(n * 0.70)
    n_val = (n - n_train) // 2

    train_parts.append(group.iloc[:n_train])
    val_parts.append(group.iloc[n_train:n_train + n_val])
    test_parts.append(group.iloc[n_train + n_val:])

train_farms = pd.concat(train_parts)
val_farms = pd.concat(val_parts)
test_farms = pd.concat(test_parts)

# 4. Extract FarmIDs
train_ids = set(train_farms["FarmID"])
val_ids = set(val_farms["FarmID"])
test_ids = set(test_farms["FarmID"])

# 5. Verify no farm leakage
assert train_ids.isdisjoint(val_ids)
assert train_ids.isdisjoint(test_ids)
assert val_ids.isdisjoint(test_ids)

# 6. Assign all observations belonging to each farm
train_df = df[df["FarmID"].isin(train_ids)].copy()
val_df = df[df["FarmID"].isin(val_ids)].copy()
test_df = df[df["FarmID"].isin(test_ids)].copy()

# 7. Save observation datasets
train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

# 8. Save split manifest
manifest = pd.concat([
    train_farms.assign(Split="train"),
    val_farms.assign(Split="validation"),
    test_farms.assign(Split="test")
])

manifest.to_csv(
    OUTPUT_DIR / "farm_split_manifest.csv",
    index=False
)

# 9. Print results
print("\n========== DATASET SPLIT REPORT ==========")

for name, data, farm_ids in [
    ("TRAIN", train_df, train_ids),
    ("VALIDATION", val_df, val_ids),
    ("TEST", test_df, test_ids)
]:
    print(f"\n{name}")
    print("Farms:", len(farm_ids))
    print("Observations:", len(data))
    print("Crop distribution:")
    print(
        manifest[manifest["Split"] == name.lower()]
        ["Crop"].value_counts().sort_index().to_string()
    )

print("\n========== LEAKAGE VALIDATION ==========")
print("Train-validation overlap:", len(train_ids & val_ids))
print("Train-test overlap:", len(train_ids & test_ids))
print("Validation-test overlap:", len(val_ids & test_ids))

print("\nTotal farms:", len(manifest))
print("Total observations:", len(train_df) + len(val_df) + len(test_df))

print("\nSaved datasets to:", OUTPUT_DIR)
