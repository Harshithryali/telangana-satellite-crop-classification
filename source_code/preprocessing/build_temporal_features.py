
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "datasets/processed/splits"
OUTPUT_DIR = ROOT / "datasets/processed/model_data"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12",
    "NDVI", "EVI", "NDWI", "SAVI"
]

def build_features(input_file, output_file):

    df = pd.read_csv(input_file)

    df["acquisition_date"] = pd.to_datetime(
        df["acquisition_date"]
    )

    # Temporal aggregation for each farm
    grouped = df.groupby(
        ["FarmID", "Crop"], sort=False
    )[FEATURES]

    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std().fillna(0).add_suffix("_std")
    minimum = grouped.min().add_suffix("_min")
    maximum = grouped.max().add_suffix("_max")
    median = grouped.median().add_suffix("_median")

    result = pd.concat(
        [mean, std, minimum, maximum, median],
        axis=1
    ).reset_index()

    # Add observation count
    counts = df.groupby("FarmID").size().rename(
        "observation_count"
    )

    result = result.merge(
        counts,
        on="FarmID",
        how="left"
    )

    result.to_csv(output_file, index=False)

    print(f"\nSaved: {output_file}")
    print("Farms:", len(result))
    print("Features:", result.shape[1] - 2)


for split in ["train", "validation", "test"]:

    input_file = SPLIT_DIR / f"{split}.csv"
    output_file = OUTPUT_DIR / f"{split}_features.csv"

    build_features(input_file, output_file)

print("\nTemporal feature engineering completed.")
