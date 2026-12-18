
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "datasets" / "raw" / "telangana_sentinel2"
    / "Telangana_Sentinel2_140_Farms.csv"
)

OUTPUT = ROOT / "results" / "analysis" / "sentinel2"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

# Recalculate indices using the stored spectral bands.
# These formulas assume surface reflectance values are scaled to 0-1.

denominator_evi = (
    df["B8"] + 6 * df["B4"] - 7.5 * df["B2"] + 1
)

df["EVI_Recalculated"] = (
    2.5 * (df["B8"] - df["B4"])
    / denominator_evi.replace(0, np.nan)
)

df["NDVI_Recalculated"] = (
    (df["B8"] - df["B4"])
    / (df["B8"] + df["B4"]).replace(0, np.nan)
)

df["EVI_Difference"] = (
    df["EVI"] - df["EVI_Recalculated"]
).abs()

df["NDVI_Difference"] = (
    df["NDVI"] - df["NDVI_Recalculated"]
).abs()

# Inspect the six previously flagged EVI observations.
q1 = df["EVI"].quantile(0.25)
q3 = df["EVI"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outliers = df[
    (df["EVI"] < lower) | (df["EVI"] > upper)
].copy()

columns = [
    "FarmID", "Crop", "acquisition_date",
    "valid_pixels", "B2", "B4", "B8",
    "EVI", "EVI_Recalculated", "EVI_Difference",
    "NDVI", "NDVI_Recalculated", "NDVI_Difference"
]

print("\n========== INDEX VERIFICATION ==========")

print("\nBand value ranges:")
print(df[["B2", "B4", "B8"]].describe())

print("\nEVI comparison:")
print(outliers[columns].to_string(index=False))

print("\nOverall median EVI difference:",
      df["EVI_Difference"].median())

print("Overall maximum EVI difference:",
      df["EVI_Difference"].max())

print("\nOverall median NDVI difference:",
      df["NDVI_Difference"].median())

outliers[columns].to_csv(
    OUTPUT / "evi_index_verification.csv",
    index=False
)

print("\nSaved:", OUTPUT / "evi_index_verification.csv")
