
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "datasets/raw/telangana_sentinel2/"
    "Telangana_Sentinel2_140_Farms_20m.csv"
)

OUTPUT_DIR = ROOT / "datasets/processed/temporal"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "telangana_temporal_sorted.csv"
SUMMARY = OUTPUT_DIR / "farm_temporal_summary.csv"

FEATURES = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI"
]

# 1. Load data
df = pd.read_csv(INPUT)

# 2. Parse dates
df["acquisition_date"] = pd.to_datetime(
    df["acquisition_date"], errors="coerce"
)

# 3. Convert features to numeric
for col in FEATURES + ["valid_pixels"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# 4. Check missing values
print("\nMissing values:")
print(df[FEATURES + ["FarmID", "Crop", "acquisition_date"]]
      .isnull().sum())

# 5. Check duplicate farm-date observations
duplicates = df.duplicated(
    subset=["FarmID", "acquisition_date"],
    keep=False
)

print("\nDuplicate farm-date records:", duplicates.sum())

# 6. Sort chronologically
df = df.sort_values(
    ["FarmID", "acquisition_date"]
).reset_index(drop=True)

# 7. Validate chronological order
date_differences = (
    df.groupby("FarmID")["acquisition_date"]
    .diff()
    .dt.days
)

print("\nNegative date intervals:", (date_differences < 0).sum())
print("Same-day intervals:", (date_differences == 0).sum())

# 8. Create farm-level temporal summary
summary = df.groupby(
    ["FarmID", "Crop", "District"],
    as_index=False
).agg(
    Observation_Count=("acquisition_date", "count"),
    First_Date=("acquisition_date", "min"),
    Last_Date=("acquisition_date", "max"),
    Median_Valid_Pixels=("valid_pixels", "median"),
    Mean_Valid_Pixels=("valid_pixels", "mean")
)

# 9. Save prepared datasets
df.to_csv(OUTPUT, index=False)
summary.to_csv(SUMMARY, index=False)

# 10. Print results
print("\n========== TEMPORAL DATASET SUMMARY ==========")
print("Total observations:", len(df))
print("Unique farms:", df["FarmID"].nunique())
print("Crop classes:", df["Crop"].nunique())
print("Satellite features:", len(FEATURES))

print("\nObservations per crop:")
print(df.groupby("Crop").size().to_string())

print("\nObservations per farm:")
print(summary["Observation_Count"].describe().to_string())

print("\nSaved files:")
print(OUTPUT)
print(SUMMARY)
