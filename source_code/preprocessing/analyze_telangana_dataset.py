"""
Telangana crop time-series dataset analysis
Input: datasets/processed/telangana_clean_timeseries.csv
Outputs: results/analysis/
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = PROJECT_ROOT / "datasets" / "processed" / "telangana_clean_timeseries.csv"
OUTPUT_DIR = PROJECT_ROOT / "results" / "analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI"
]

def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}\n"
            "Copy the latest clean CSV into datasets/processed/ and rename it "
            "telangana_clean_timeseries.csv."
        )

    df = pd.read_csv(INPUT_FILE)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    print("\n========== DATASET OVERVIEW ==========")
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Unique farms: {df['FarmID'].nunique()}")
    print(f"Crop types: {df['Crop'].nunique()}")
    print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
    print("\nCrop distribution:\n", df["Crop"].value_counts())
    print("\nFarm-wise observation counts:\n", df["FarmID"].value_counts().sort_index())
    print("\nQC status distribution:\n", df["QC_Status"].value_counts())

    print("\n========== DATA QUALITY ==========")
    print("Missing values in feature columns:\n", df[FEATURES].isna().sum())
    print("\nFeature summary:\n", df[FEATURES].describe().round(4).to_string())

    # Save tabular summaries
    df["Date"].dt.month.value_counts().sort_index().rename_axis("Month").to_csv(
        OUTPUT_DIR / "observations_by_month.csv"
    )
    df.groupby("Crop").size().rename("Observations").to_csv(
        OUTPUT_DIR / "crop_distribution.csv"
    )
    df.groupby("FarmID").agg(
        Crop=("Crop", "first"),
        Observations=("Date", "count"),
        First_Date=("Date", "min"),
        Last_Date=("Date", "max"),
        Mean_Image_Count=("Image_Count", "mean")
    ).to_csv(OUTPUT_DIR / "farm_summary.csv")

    # Plot 1: crop distribution
    crop_counts = df["Crop"].value_counts()
    plt.figure(figsize=(8, 5))
    crop_counts.plot(kind="bar")
    plt.title("Crop-wise Observation Distribution")
    plt.xlabel("Crop")
    plt.ylabel("Number of observations")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "crop_distribution.png", dpi=200)
    plt.close()

    # Plot 2: farm-wise observation counts
    farm_counts = df.groupby("FarmID").size().sort_values(ascending=False)
    plt.figure(figsize=(9, 5))
    farm_counts.plot(kind="bar")
    plt.title("Farm-wise Observation Counts")
    plt.xlabel("Farm ID")
    plt.ylabel("Number of observations")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "farm_observations.png", dpi=200)
    plt.close()

    # Plot 3: acquisition dates over time
    monthly = df.dropna(subset=["Date"]).set_index("Date").resample("MS").size()
    plt.figure(figsize=(9, 5))
    monthly.plot(marker="o")
    plt.title("Satellite Observations Over Time")
    plt.xlabel("Month")
    plt.ylabel("Number of farm-date observations")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_observations.png", dpi=200)
    plt.close()

    # Plot 4: crop-wise NDVI distribution
    plt.figure(figsize=(9, 5))
    df.boxplot(column="NDVI", by="Crop", rot=30)
    plt.title("NDVI Distribution by Crop")
    plt.suptitle("")
    plt.xlabel("Crop")
    plt.ylabel("NDVI")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "ndvi_by_crop.png", dpi=200)
    plt.close()

    print(f"\nAnalysis complete. Outputs saved in:\n{OUTPUT_DIR}")
    print("Generated: crop_distribution.csv, farm_summary.csv, "
          "observations_by_month.csv and four PNG plots.")

if __name__ == "__main__":
    main()
