
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "datasets" / "raw" / "telangana_sentinel2"
FARM_FILE = ROOT / "datasets" / "processed" / "telangana_balanced_140_farms.csv"

OBS_FILE = DATA / "Telangana_Sentinel2_140_Farms_20m.csv"

farms = pd.read_csv(FARM_FILE)
print("Farm CSV columns:", farms.columns.tolist())
observations = pd.read_csv(OBS_FILE)

farms["FarmID"] = farms["FarmID"].astype(str)
observations["FarmID"] = observations["FarmID"].astype(str)

# Farm-level observation quality
quality = observations.groupby("FarmID").agg(
    Observation_Count=("valid_pixels", "size"),
    Median_Pixels=("valid_pixels", "median"),
    Mean_Pixels=("valid_pixels", "mean")
).reset_index()

# Join with farm area and crop information
result = farms[
    ["FarmID", "Crop", "District", "Area_Hectares"]
].merge(quality, on="FarmID", how="left")

result = result.rename(columns={
    "Area_Hectares": "Area_Ha"
})

result["Median_Pixel_Coverage_Ha"] = (
    result["Median_Pixels"] * 0.04
)

result["Coverage_Percentage"] = (
    result["Median_Pixel_Coverage_Ha"] /
    result["Area_Ha"] * 100
)

result = result.sort_values("Median_Pixels")

print("\n========== AREA VS PIXEL QUALITY ==========")
print("Farms:", len(result))
print("Farms without observations:", result["Median_Pixels"].isna().sum())

print("\nLowest 20 farms:")
print(
    result[
        [
            "FarmID", "Crop", "District", "Area_Ha",
            "Observation_Count", "Median_Pixels",
            "Coverage_Percentage"
        ]
    ].head(20).to_string(index=False)
)

print("\nArea and median pixel correlation:")
print(result[["Area_Ha", "Median_Pixels"]].corr())

output = ROOT / "results" / "analysis" / "sentinel2"
output.mkdir(parents=True, exist_ok=True)

result.to_csv(
    output / "farm_area_vs_pixel_quality.csv",
    index=False
)

print("\nSaved farm_area_vs_pixel_quality.csv")
