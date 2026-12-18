
import pandas as pd
from shapely import wkt

ROOT = "."
farm_id = 1329795

farms = pd.read_csv(
    f"{ROOT}/datasets/processed/telangana_balanced_140_farms.csv"
)

farm = farms.loc[farms["FarmID"] == farm_id].iloc[0]
geometry = wkt.loads(farm["geometry"])

print("\n--- FARM GEOMETRY INSPECTION ---")
print("FarmID:", farm["FarmID"])
print("Crop:", farm["Crop"])
print("District:", farm["District"])
print("Area (hectares):", farm["Area_Hectares"])
print("Geometry type:", geometry.geom_type)
print("Geometry valid:", geometry.is_valid)
print("Number of coordinates:", len(geometry.exterior.coords))
print("Bounds:", geometry.bounds)
print("Perimeter (degrees):", geometry.length)
print("Centroid:", geometry.centroid)
print("WKT:")
print(geometry.wkt)
