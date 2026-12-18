from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "datasets" / "raw" / "telangana_sentinel2"
    / "Telangana_Sentinel2_140_Farms_20m.csv"
)

FARM_INPUT = (
    ROOT / "datasets" / "processed"
    / "telangana_balanced_140_farms.csv"
)

OUTPUT = ROOT / "results" / "analysis" / "sentinel2"
OUTPUT.mkdir(parents=True, exist_ok=True)

# Load datasets
print("\nReading Sentinel-2 file:", INPUT)

df = pd.read_csv(INPUT)
farms = pd.read_csv(FARM_INPUT)

print("Loaded observations:", len(df))
print("Loaded file columns:", df.columns.tolist())

df["FarmID"] = df["FarmID"].astype(str)
farms["FarmID"] = farms["FarmID"].astype(str)

df["acquisition_date"] = pd.to_datetime(
    df["acquisition_date"], errors="coerce"
)

# Feature columns
bands = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12"
]

indices = ["NDVI", "EVI", "NDWI", "SAVI"]
features = bands + indices

# Basic dataset summary
print("\n========== SENTINEL-2 DATASET AUDIT ==========")
print("Total observations:", len(df))
print("Unique farms with observations:", df["FarmID"].nunique())
print("Selected farms:", farms["FarmID"].nunique())
print("Unique acquisition dates:", df["acquisition_date"].nunique())
print("Date range:", df["acquisition_date"].min(),
      "to", df["acquisition_date"].max())

# Missing farms
missing_farms = farms[
    ~farms["FarmID"].isin(df["FarmID"])
].copy()

print("\nFarms without observations:", len(missing_farms))
print(missing_farms[["FarmID", "Crop", "District"]])

missing_farms.to_csv(
    OUTPUT / "farms_without_observations.csv",
    index=False
)

# Farm observation counts
farm_counts = (
    df.groupby(["FarmID", "Crop", "District"])
    .size()
    .reset_index(name="Observation_Count")
)

farm_counts.to_csv(
    OUTPUT / "observations_per_farm.csv",
    index=False
)

# Farms with fewer than 5 observations
low_observation_farms = farm_counts[
    farm_counts["Observation_Count"] < 5
]

low_observation_farms.to_csv(
    OUTPUT / "farms_with_low_observations.csv",
    index=False
)

# Crop-wise summary
crop_summary = df.groupby("Crop").agg(
    Observation_Count=("FarmID", "size"),
    Farm_Count=("FarmID", "nunique"),
    Unique_Dates=("acquisition_date", "nunique"),
    Median_Valid_Pixels=("valid_pixels", "median")
).reset_index()

crop_summary.to_csv(
    OUTPUT / "crop_temporal_summary.csv",
    index=False
)

# Low valid-pixel observations
low_pixels = df[df["valid_pixels"] < 5].copy()

low_pixels.to_csv(
    OUTPUT / "low_valid_pixel_observations.csv",
    index=False
)

# Feature statistics
feature_summary = df[features].describe().T

feature_summary.to_csv(
    OUTPUT / "spectral_feature_statistics.csv"
)

# IQR-based EVI outlier flagging
q1 = df["EVI"].quantile(0.25)
q3 = df["EVI"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

evi_outliers = df[
    (df["EVI"] < lower) | (df["EVI"] > upper)
].copy()

evi_outliers.to_csv(
    OUTPUT / "evi_outlier_observations.csv",
    index=False
)

# Duplicate farm-date check
duplicates = df[
    df.duplicated(
        subset=["FarmID", "acquisition_date"],
        keep=False
    )
].copy()

duplicates.to_csv(
    OUTPUT / "duplicate_farm_date_observations.csv",
    index=False
)

# Missing feature values
missing_features = df[features].isnull().sum()

print("\nMissing feature values:")
print(missing_features)

print("\nLow valid-pixel observations:", len(low_pixels))
print("Farms with fewer than 5 observations:",
      len(low_observation_farms))
print("Potential EVI outliers:", len(evi_outliers))
print("Duplicate farm-date records:", len(duplicates))

print("\nCrop-wise summary:")
print(crop_summary.to_string(index=False))

print("\nEVI IQR limits:", lower, "to", upper)

print("\nAudit reports saved in:")
print(OUTPUT)
