
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

FARM_FILE = ROOT / "datasets/processed/telangana_balanced_140_farms.csv"

OBS_FILE = (
    ROOT / "datasets/raw/telangana_sentinel2/"
    "Telangana_Sentinel2_140_Farms_20m.csv"
)

OUTPUT_DIR = ROOT / "results/analysis/sentinel2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load datasets
farms = pd.read_csv(FARM_FILE)
observations = pd.read_csv(OBS_FILE)

# 2. Normalize FarmID for reliable merging
farms["FarmID"] = farms["FarmID"].astype(str).str.strip()
observations["FarmID"] = observations["FarmID"].astype(str).str.strip()

# 3. Convert numerical and date columns
observations["valid_pixels"] = pd.to_numeric(
    observations["valid_pixels"], errors="coerce"
)

observations["acquisition_date"] = pd.to_datetime(
    observations["acquisition_date"], errors="coerce"
)

# 4. Build farm-level observation statistics
records = []

for _, farm in farms.iterrows():

    farm_obs = observations[
        observations["FarmID"] == farm["FarmID"]
    ].copy()

    pixel_values = farm_obs["valid_pixels"].dropna()

    obs_count = len(farm_obs)

    if obs_count > 0:
        first_date = farm_obs["acquisition_date"].min()
        last_date = farm_obs["acquisition_date"].max()

        date_span = (
            (last_date - first_date).days
            if pd.notna(first_date) and pd.notna(last_date)
            else np.nan
        )

        median_pixels = pixel_values.median()
        mean_pixels = pixel_values.mean()

        low_pixel_pct = (
            (pixel_values < 5).sum() / len(pixel_values) * 100
            if len(pixel_values) > 0 else np.nan
        )

        min_pixels = pixel_values.min()
        max_pixels = pixel_values.max()

    else:
        first_date = pd.NaT
        last_date = pd.NaT
        date_span = np.nan
        median_pixels = np.nan
        mean_pixels = np.nan
        low_pixel_pct = np.nan
        min_pixels = np.nan
        max_pixels = np.nan

    if obs_count == 0:
        status = "NO_OBSERVATIONS"
    elif obs_count < 5:
        status = "VERY_FEW_OBSERVATIONS"
    elif median_pixels < 5:
        status = "LOW_MEDIAN_PIXEL_COUNT"
    elif low_pixel_pct > 50:
        status = "MOSTLY_LOW_PIXEL_OBSERVATIONS"
    else:
        status = "ACCEPTABLE_INITIAL_QUALITY"

    records.append({
        "FarmID": farm["FarmID"],
        "Crop": farm["Crop"],
        "District": farm["District"],
        "Area_Hectares": farm["Area_Hectares"],
        "Observation_Count": obs_count,
        "First_Observation": first_date,
        "Last_Observation": last_date,
        "Date_Span_Days": date_span,
        "Median_Valid_Pixels": median_pixels,
        "Mean_Valid_Pixels": mean_pixels,
        "Minimum_Valid_Pixels": min_pixels,
        "Maximum_Valid_Pixels": max_pixels,
        "Low_Pixel_Observation_Percent": low_pixel_pct,
        "QC_Status": status
    })

# 5. Save farm-level quality report
report = pd.DataFrame(records)

report = report.sort_values(
    ["QC_Status", "Crop", "FarmID"]
)

report_path = OUTPUT_DIR / "final_farm_quality_report.csv"
report.to_csv(report_path, index=False)

# 6. Print overall statistics
print("\n========== FINAL DATASET QUALITY REPORT ==========")

print("Selected farms:", len(farms))
print("Farms with observations:", (report["Observation_Count"] > 0).sum())
print("Farms without observations:", (report["Observation_Count"] == 0).sum())
print("Total observations:", len(observations))

print("\nQC status distribution:")
print(report["QC_Status"].value_counts().to_string())

print("\nCrop-wise observation summary:")
print(
    report.groupby("Crop").agg(
        Farms=("FarmID", "count"),
        Farms_With_Observations=(
            "Observation_Count",
            lambda x: (x > 0).sum()
        ),
        Total_Observations=("Observation_Count", "sum"),
        Median_Observations=("Observation_Count", "median"),
        Median_Valid_Pixels=("Median_Valid_Pixels", "median")
    ).to_string()
)

print("\nFarms requiring attention:")
attention = report[
    report["QC_Status"] != "ACCEPTABLE_INITIAL_QUALITY"
]

print(
    attention[
        [
            "FarmID",
            "Crop",
            "District",
            "Observation_Count",
            "Median_Valid_Pixels",
            "Low_Pixel_Observation_Percent",
            "QC_Status"
        ]
    ].to_string(index=False)
)

print("\nReport saved to:")
print(report_path)
