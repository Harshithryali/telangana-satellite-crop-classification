
from pathlib import Path
import pandas as pd
import geopandas as gpd
from shapely import wkt
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "datasets" / "processed" / "Train.csv"
OUTPUT_DIR = ROOT / "results" / "analysis" / "zindi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("Loading Telangana Zindi dataset...")

    df = pd.read_csv(INPUT_FILE)

    print("\n========== DATASET OVERVIEW ==========")
    print("Total records:", len(df))
    print("Total columns:", len(df.columns))
    print("Unique farms:", df["FarmID"].nunique())
    print("Unique crops:", df["Crop"].nunique())

    print("\n========== CROP DISTRIBUTION ==========")
    print(df["Crop"].value_counts(dropna=False))

    print("\n========== DISTRICT DISTRIBUTION ==========")
    print(df["District"].value_counts(dropna=False))

    print("\n========== FARM ID CHECK ==========")
    print("Duplicate FarmIDs:", df["FarmID"].duplicated().sum())

    print("\n========== MISSING VALUES ==========")
    print(df.isnull().sum())

    print("\n========== DATE ANALYSIS ==========")
    for column in ["SDate", "HDate"]:
        df[column] = pd.to_datetime(df[column], errors="coerce")
        print(f"\n{column}:")
        print("Valid dates:", df[column].notna().sum())
        print("Invalid dates:", df[column].isna().sum())
        print("Date range:", df[column].min(), "to", df[column].max())

    print("\n========== GEOMETRY CHECK ==========")

    geometries = df["geometry"].apply(
        lambda value: wkt.loads(value) if isinstance(value, str) else None
    )

    geometry_valid = geometries.apply(
        lambda geom: geom is not None
        and not geom.is_empty
        and geom.is_valid
        and geom.geom_type == "Polygon"
    )

    print("Valid polygons:", geometry_valid.sum())
    print("Invalid geometries:", (~geometry_valid).sum())

    # Save useful summaries
    df["SDate"].dt.month.value_counts().sort_index().rename_axis(
        "Month"
    ).to_csv(OUTPUT_DIR / "sowing_month_distribution.csv")

    df["Crop"].value_counts().to_csv(
        OUTPUT_DIR / "crop_distribution.csv"
    )

    df["District"].value_counts().to_csv(
        OUTPUT_DIR / "district_distribution.csv"
    )

    # Crop distribution plot
    plt.figure(figsize=(10, 5))
    df["Crop"].value_counts().plot(kind="bar")
    plt.title("Zindi Telangana Crop Distribution")
    plt.xlabel("Crop")
    plt.ylabel("Number of farms")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "zindi_crop_distribution.png", dpi=200)
    plt.close()

    print("\nAnalysis completed.")
    print("Results saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
