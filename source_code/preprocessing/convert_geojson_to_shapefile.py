
from pathlib import Path
import geopandas as gpd
import zipfile

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "datasets" / "processed"
    / "telangana_balanced_140_farms.geojson"
)

OUTPUT_DIR = ROOT / "datasets" / "processed" / "gee_upload"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SHP_DIR = OUTPUT_DIR / "telangana_farms"
SHP_DIR.mkdir(parents=True, exist_ok=True)

SHP_PATH = SHP_DIR / "telangana_farms.shp"
ZIP_PATH = OUTPUT_DIR / "telangana_balanced_140_farms.zip"

# Read GeoJSON
gdf = gpd.read_file(INPUT)

# Keep essential attributes with Shapefile-compatible field names
columns = [
    "FarmID",
    "Crop",
    "District",
    "SDate",
    "HDate",
    "Season",
    "Area_Hectares",
    "geometry"
]

gdf = gdf[columns].copy()

# Use short field names (Shapefile limit: 10 characters)
gdf = gdf.rename(columns={
    "Area_Hectares": "Area_Ha"
})

# Store dates as text
gdf["SDate"] = gdf["SDate"].astype(str)
gdf["HDate"] = gdf["HDate"].astype(str)

# Export Shapefile
gdf.to_file(SHP_PATH, driver="ESRI Shapefile")

# Zip all required Shapefile components
with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    for file in SHP_DIR.iterdir():
        if file.suffix.lower() in [".shp", ".shx", ".dbf", ".prj", ".cpg"]:
            z.write(file, arcname=file.name)

print("========== SHAPEFILE EXPORT ==========")
print("Features:", len(gdf))
print("Unique FarmIDs:", gdf["FarmID"].nunique())
print("CRS:", gdf.crs)
print("Invalid geometries:", (~gdf.geometry.is_valid).sum())
print("ZIP created:", ZIP_PATH)
