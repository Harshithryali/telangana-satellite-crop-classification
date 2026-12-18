
from pathlib import Path
import pandas as pd
from shapely import wkt
from pyproj import Geod

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "datasets" / "processed" / "Train.csv"
OUTPUT = ROOT / "results" / "analysis" / "zindi"
OUTPUT.mkdir(parents=True, exist_ok=True)

geod = Geod(ellps="WGS84")


def inspect_geometry(value):
    try:
        geom = wkt.loads(value)

        if geom.is_empty or not geom.is_valid:
            return pd.Series([False, None, None, None])

        if geom.geom_type != "Polygon":
            return pd.Series([False, None, None, None])

        minx, miny, maxx, maxy = geom.bounds

        # Check whether coordinates look like longitude/latitude
        coordinate_check = (
            -180 <= minx <= 180
            and -180 <= maxx <= 180
            and -90 <= miny <= 90
            and -90 <= maxy <= 90
        )

        if not coordinate_check:
            return pd.Series([False, None, None, None])

        area, perimeter = geod.geometry_area_perimeter(geom)

        return pd.Series([
            True,
            abs(area) / 10000,
            minx,
            miny
        ])

    except Exception:
        return pd.Series([False, None, None, None])


def main():
    df = pd.read_csv(INPUT)

    print("Inspecting farm polygons and crop seasons...")

    # Geometry analysis
    df[["Geometry_Valid", "Area_Hectares",
        "Longitude", "Latitude"]] = df["geometry"].apply(
        inspect_geometry
    )

    # Date analysis
    df["SDate"] = pd.to_datetime(df["SDate"], errors="coerce")
    df["HDate"] = pd.to_datetime(df["HDate"], errors="coerce")

    df["Crop_Duration_Days"] = (
        df["HDate"] - df["SDate"]
    ).dt.days

    df["Date_Order_Valid"] = (
        df["SDate"].notna()
        & df["HDate"].notna()
        & (df["Crop_Duration_Days"] >= 0)
    )

    print("\n========== GEOMETRY ==========")
    print("Valid polygons:", df["Geometry_Valid"].sum())
    print("Invalid polygons:", (~df["Geometry_Valid"]).sum())

    print("\nArea statistics (hectares):")
    print(df["Area_Hectares"].describe().round(3))

    print("\n========== CROP-WISE AREA ==========")
    print(
        df.groupby("Crop")["Area_Hectares"]
        .agg(["count", "median", "min", "max"])
        .round(3)
    )

    print("\n========== CROP SEASON ==========")
    print("Valid date order:", df["Date_Order_Valid"].sum())
    print("Invalid date order:", (~df["Date_Order_Valid"]).sum())

    print("\nCrop duration statistics:")
    print(df.groupby("Crop")["Crop_Duration_Days"]
          .describe().round(1))

    print("\n========== CROP BY DISTRICT ==========")
    print(pd.crosstab(df["District"], df["Crop"]))

    # Save full inspection
    df.to_csv(OUTPUT / "zindi_farm_geometry_inspection.csv",
              index=False)

    # Save summaries
    df.groupby("Crop")["Area_Hectares"].agg(
        ["count", "median", "min", "max"]
    ).to_csv(OUTPUT / "crop_area_summary.csv")

    pd.crosstab(df["District"], df["Crop"]).to_csv(
        OUTPUT / "district_crop_distribution.csv"
    )

    print("\nInspection completed.")
    print("Files saved in:", OUTPUT)


if __name__ == "__main__":
    main()
