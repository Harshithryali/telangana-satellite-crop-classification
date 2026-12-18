
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "datasets" / "processed" / "Train.csv"
OUTPUT = ROOT / "results" / "analysis" / "zindi"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Calculate polygon areas and crop durations
inspection_file = OUTPUT / "zindi_farm_geometry_inspection.csv"
df = pd.read_csv(inspection_file)

df["SDate"] = pd.to_datetime(df["SDate"], errors="coerce")
df["HDate"] = pd.to_datetime(df["HDate"], errors="coerce")
df["Crop_Duration_Days"] = (df["HDate"] - df["SDate"]).dt.days

# Keep valid polygons with at least 0.1 hectare.
# This is an exploratory screening threshold, not a scientific cutoff.
candidates = df[
    (df["Geometry_Valid"] == True)
    & (df["Area_Hectares"] >= 0.1)
    & (df["Date_Order_Valid"] == True)
].copy()

# Flag unusually long durations for review.
# Do not automatically discard them.
candidates["Long_Duration_Flag"] = (
    candidates["Crop_Duration_Days"] > 365
)

# Save all candidate farms
candidates.to_csv(
    OUTPUT / "candidate_farms_all.csv",
    index=False
)

# Crop-wise summary
crop_summary = candidates.groupby("Crop").agg(
    Candidate_Farms=("FarmID", "count"),
    Median_Area_Ha=("Area_Hectares", "median"),
    Median_Duration_Days=("Crop_Duration_Days", "median"),
    Long_Duration_Records=("Long_Duration_Flag", "sum")
).round(2)

crop_summary.to_csv(OUTPUT / "candidate_crop_summary.csv")

# District and crop combinations
district_crop = pd.crosstab(
    candidates["District"],
    candidates["Crop"]
)

district_crop.to_csv(
    OUTPUT / "candidate_district_crop_summary.csv"
)

print("\n========== CANDIDATE FARM RESULTS ==========")
print("Total candidate farms:", len(candidates))
print("\nCrop-wise candidate summary:")
print(crop_summary)

print("\nLong-duration records requiring review:",
      candidates["Long_Duration_Flag"].sum())

print("\nDistrict-wise crop availability:")
print(district_crop)

print("\nSaved candidate reports in:", OUTPUT)
