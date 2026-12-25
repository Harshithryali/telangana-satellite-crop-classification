
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio

from shapely.geometry import Polygon


ROOT = Path(__file__).resolve().parents[2]

INPUT_RASTER = ROOT / "results" / "maps" / "crop_classification.tif"

FARM_GEOJSON = (
    ROOT / "datasets" / "processed"
    / "compact_multicrop_farms.geojson"
)

OUTPUT_CSV = ROOT / "results" / "metrics" / "crop_acreage.csv"

CLASS_NAMES = {
    1: "Bengal Gram",
    2: "Chillies",
    3: "Cotton",
    4: "Groundnut",
    5: "Maize",
    6: "Paddy",
    7: "Red Gram"
}

SQM_PER_HECTARE = 10000
SQM_PER_ACRE = 4046.8564224


def calculate_acreage(
    raster_path=INPUT_RASTER,
    farm_id=None,
    save_csv=True
):
    """
    Calculate crop acreage using pixel-farm polygon intersections.

    Each classified pixel contributes only the area lying
    inside the selected farm boundary.
    """

    raster_path = Path(raster_path)

    if not raster_path.exists():
        raise FileNotFoundError(raster_path)

    if not FARM_GEOJSON.exists():
        raise FileNotFoundError(FARM_GEOJSON)

    farms = gpd.read_file(FARM_GEOJSON)

    if farm_id is not None:

        farms = farms[
            farms["FarmID"].astype(str) == str(farm_id)
        ]

    if len(farms) != 1:
        raise ValueError(
            "Exactly one farm must be selected. "
            f"Found {len(farms)} farm records."
        )

    with rasterio.open(raster_path) as src:

        if src.crs is None or not src.crs.is_projected:
            raise ValueError(
                "A projected raster CRS is required."
            )

        raster = src.read(1)
        transform = src.transform
        raster_crs = src.crs
        nodata = src.nodata

    # Reproject farm boundary to raster CRS.
    farm = farms.to_crs(raster_crs)
    farm_geometry = farm.geometry.iloc[0]

    if farm_geometry.is_empty or not farm_geometry.is_valid:
        raise ValueError("Farm geometry is empty or invalid.")

    farm_area_m2 = farm_geometry.area

    # Store accumulated intersection area per crop.
    crop_areas = {
        code: 0.0 for code in CLASS_NAMES
    }

    crop_pixels = {
        code: 0 for code in CLASS_NAMES
    }

    # Iterate through raster pixels.
    height, width = raster.shape

    for row in range(height):

        for col in range(width):

            code = int(raster[row, col])

            if code not in CLASS_NAMES:
                continue

            if nodata is not None and code == nodata:
                continue

            # Construct the actual pixel polygon.
            x1, y1 = transform * (col, row)
            x2, y2 = transform * (col + 1, row + 1)

            pixel_polygon = Polygon([
                (x1, y1),
                (x2, y1),
                (x2, y2),
                (x1, y2)
            ])

            intersection = pixel_polygon.intersection(
                farm_geometry
            )

            intersection_area = intersection.area

            if intersection_area > 0:

                crop_areas[code] += intersection_area
                crop_pixels[code] += 1

    records = []

    for code, crop in CLASS_NAMES.items():

        area_m2 = crop_areas[code]

        records.append({
            "Crop": crop,
            "Class_Code": code,
            "Pixel_Count": crop_pixels[code],
            "Area_m2": round(area_m2, 2),
            "Area_Hectares": round(
                area_m2 / SQM_PER_HECTARE, 4
            ),
            "Area_Acres": round(
                area_m2 / SQM_PER_ACRE, 4
            )
        })

    df = pd.DataFrame(records)

    total_classified_area = sum(crop_areas.values())

    summary = {
        "farm_id": farm_id,
        "farm_area_hectares": round(
            farm_area_m2 / SQM_PER_HECTARE, 4
        ),
        "total_classified_area_m2": round(
            total_classified_area, 2
        ),
        "total_classified_area_hectares": round(
            total_classified_area / SQM_PER_HECTARE, 4
        ),
        "total_classified_area_acres": round(
            total_classified_area / SQM_PER_ACRE, 4
        )
    }

    if save_csv:

        OUTPUT_CSV.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        df.to_csv(OUTPUT_CSV, index=False)

    return df, summary


if __name__ == "__main__":

    df, summary = calculate_acreage(
        farm_id=1327339
    )

    print("\nCROP-WISE ACREAGE ESTIMATION")
    print("=" * 65)

    print(df.to_string(index=False))

    print("\nFarm and area summary:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nSaved:", OUTPUT_CSV)
