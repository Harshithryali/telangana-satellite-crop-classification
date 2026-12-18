
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "results" / "analysis" / "sentinel2"

farm_counts = pd.read_csv(
    BASE / "observations_per_farm.csv"
)

low_pixels = pd.read_csv(
    BASE / "low_valid_pixel_observations.csv"
)

evi_outliers = pd.read_csv(
    BASE / "evi_outlier_observations.csv"
)

missing_farms = pd.read_csv(
    BASE / "farms_without_observations.csv"
)

print("\n========== DETAILED QUALITY INVESTIGATION ==========")

# 1. Valid pixel distribution
print("\n1. VALID PIXEL DISTRIBUTION")

print(
    pd.cut(
        pd.read_csv(
            ROOT / "datasets" / "raw" / "telangana_sentinel2"
            / "Telangana_Sentinel2_140_Farms.csv"
        )["valid_pixels"],
        bins=[0, 1, 2, 4, 9, 19, 100],
        labels=[
            "1 pixel",
            "2 pixels",
            "3-4 pixels",
            "5-9 pixels",
            "10-19 pixels",
            "20+ pixels"
        ],
        include_lowest=True
    ).value_counts().sort_index()
)

# 2. Farms with low observation counts
print("\n2. FARMS WITH FEWER THAN 5 OBSERVATIONS")
print(
    farm_counts[
        farm_counts["Observation_Count"] < 5
    ].to_string(index=False)
)

# 3. EVI outlier records
print("\n3. EVI OUTLIER RECORDS")

columns = [
    "FarmID", "Crop", "District",
    "acquisition_date", "EVI",
    "NDVI", "valid_pixels"
]

print(evi_outliers[columns].to_string(index=False))

# 4. Low-pixel observations by crop
print("\n4. LOW-PIXEL OBSERVATIONS BY CROP")

print(
    low_pixels.groupby("Crop").size()
    .sort_values(ascending=False)
)

# 5. Missing farms
print("\n5. FARMS WITHOUT SATELLITE OBSERVATIONS")
print(
    missing_farms[
        ["FarmID", "Crop", "District", "SDate", "HDate"]
    ].to_string(index=False)
)

# 6. Save combined investigation summary
summary = low_pixels.groupby("Crop").agg(
    Low_Pixel_Observations=("FarmID", "size"),
    Affected_Farms=("FarmID", "nunique")
)

summary.to_csv(
    BASE / "low_pixel_crop_summary.csv"
)

print("\nInvestigation completed.")
print("Reports saved in:", BASE)
