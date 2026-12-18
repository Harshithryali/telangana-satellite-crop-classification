
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "datasets" / "raw" / "telangana_sentinel2"
    / "Telangana_Sentinel2_140_Farms_20m.csv"
)

OUTPUT = ROOT / "results" / "analysis" / "sentinel2"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(FILE)

# Summarize valid pixels for every farm
summary = df.groupby(
    ["FarmID", "Crop", "District"]
).agg(
    Observation_Count=("valid_pixels", "size"),
    Mean_Pixels=("valid_pixels", "mean"),
    Median_Pixels=("valid_pixels", "median"),
    Min_Pixels=("valid_pixels", "min"),
    Low_Pixel_Count=("valid_pixels", lambda x: (x < 5).sum())
).reset_index()

summary["Low_Pixel_Percentage"] = (
    summary["Low_Pixel_Count"] /
    summary["Observation_Count"] * 100
)

summary = summary.sort_values(
    ["Median_Pixels", "Observation_Count"]
)

summary.to_csv(
    OUTPUT / "farm_pixel_quality_summary.csv",
    index=False
)

print("\n========== FARM PIXEL QUALITY ==========")
print("Total farms:", len(summary))

print("\nFarms by median pixel count:")
print(
    summary.groupby(
        pd.cut(
            summary["Median_Pixels"],
            bins=[0, 2, 4, 9, 19, float("inf")],
            labels=["1–2", "3–4", "5–9", "10–19", "20+"]
        ),
        observed=False
    ).size()
)

print("\n10 farms with lowest median pixels:")
print(summary.head(10).to_string(index=False))

print("\nFarms with more than 50% low-pixel observations:")
print(
    summary[summary["Low_Pixel_Percentage"] > 50]
    .to_string(index=False)
)

print("\nSaved:", OUTPUT / "farm_pixel_quality_summary.csv")
