
from pathlib import Path
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "datasets" / "processed" / "telangana_balanced_140_farms.csv"
OUTPUT = ROOT / "datasets" / "processed" / "telangana_balanced_140_farms.geojson"

# Read selected farms
df = pd.read_csv(INPUT)

# Convert WKT geometry into spatial geometry
gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.GeoSeries.from_wkt(df["geometry"]),
    crs="EPSG:4326"
)

# Remove the original text geometry column
gdf = gdf.drop(columns=["geometry"], errors="ignore")

# Restore the active geometry column
gdf = gpd.GeoDataFrame(
    df.drop(columns=["geometry"]),
    geometry=gpd.GeoSeries.from_wkt(df["geometry"]),
    crs="EPSG:4326"
)

# Validate geometries
invalid = (~gdf.geometry.is_valid).sum()

if invalid > 0:
    raise ValueError(f"Found {invalid} invalid geometries.")

# Export GeoJSON
gdf.to_file(OUTPUT, driver="GeoJSON")

print("========== GEOJSON EXPORT ==========")
print("Total farms:", len(gdf))
print("Unique farms:", gdf["FarmID"].nunique())
print("CRS:", gdf.crs)
print("Invalid geometries:", invalid)
print("Crop distribution:")
print(gdf["Crop"].value_counts().sort_index())
print("\nSaved:", OUTPUT)
