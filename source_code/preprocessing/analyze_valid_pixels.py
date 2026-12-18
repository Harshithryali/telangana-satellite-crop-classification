
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = (
    ROOT / "datasets" / "raw" / "telangana_sentinel2"
    / "Telangana_Sentinel2_140_Farms_20m.csv"
)

df = pd.read_csv(FILE)

print("\n========== VALID PIXEL ANALYSIS ==========")

print("\nValid pixel distribution:")
print(df["valid_pixels"].describe())

print("\nPixel count categories:")
bins = [0, 1, 4, 9, 19, float("inf")]
labels = ["1 pixel", "2–4 pixels", "5–9 pixels",
          "10–19 pixels", "20+ pixels"]

df["Pixel_Category"] = pd.cut(
    df["valid_pixels"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

print(df["Pixel_Category"].value_counts().sort_index())

print("\nLow pixel observations by crop:")
print(
    df[df["valid_pixels"] < 5]
    .groupby("Crop")
    .size()
    .sort_values(ascending=False)
)

print("\nFarms with the lowest median valid pixels:")
print(
    df.groupby(["FarmID", "Crop", "District"])["valid_pixels"]
    .median()
    .sort_values()
    .head(15)
)
