
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "datasets" / "raw" / "telangana_sentinel2"

OLD_FILE = DATA_DIR / "Telangana_Sentinel2_140_Farms.csv"
NEW_FILE = DATA_DIR / "Telangana_Sentinel2_140_Farms_20m.csv"

old = pd.read_csv(OLD_FILE)
new = pd.read_csv(NEW_FILE)

old["FarmID"] = old["FarmID"].astype(str)
new["FarmID"] = new["FarmID"].astype(str)

key = ["FarmID", "acquisition_date"]

features = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI",
    "valid_pixels"
]

print("\n========== EXTRACTION COMPARISON ==========")
print("Original observations:", len(old))
print("Revised observations:", len(new))

print("Original unique farms:", old["FarmID"].nunique())
print("Revised unique farms:", new["FarmID"].nunique())

comparison = old[key + features].merge(
    new[key + features],
    on=key,
    how="outer",
    suffixes=("_old", "_new"),
    indicator=True
)

print("\nRecord matching:")
print(comparison["_merge"].value_counts())

matched = comparison[comparison["_merge"] == "both"].copy()

print("\nMatched observations:", len(matched))

print("\nFeature differences:")
for feature in features:
    old_col = feature + "_old"
    new_col = feature + "_new"

    difference = (
        pd.to_numeric(matched[new_col], errors="coerce")
        - pd.to_numeric(matched[old_col], errors="coerce")
    ).abs()

    print(
        f"{feature:12s} "
        f"Mean difference: {difference.mean():.8f} | "
        f"Maximum difference: {difference.max():.8f} | "
        f"Changed records: {(difference > 1e-8).sum()}"
    )

print("\nComparison completed.")
