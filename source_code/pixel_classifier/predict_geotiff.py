
from pathlib import Path

import joblib
import numpy as np
import rasterio

try:
    from .geotiff_preprocessing import load_geotiff
except ImportError:
    from geotiff_preprocessing import load_geotiff


ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "results" / "models" / "sentinel2_pixel_rf.joblib"
OUTPUT_DIR = ROOT / "results" / "maps"

UNKNOWN_LABEL = 0


def predict_geotiff(input_path, output_name="crop_classification.tif"):

    input_path = Path(input_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    classes = bundle["classes"]

    X, metadata = load_geotiff(input_path)

    height = metadata["height"]
    width = metadata["width"]
    valid_mask = metadata["valid_mask"]

    classification = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    class_to_code = {
        crop: index + 1
        for index, crop in enumerate(classes)
    }

    if len(X) > 0:
        predictions = model.predict(X)

        predicted_codes = np.array(
            [class_to_code[crop] for crop in predictions],
            dtype=np.uint8
        )

        classification[valid_mask] = predicted_codes

    profile = metadata["profile"].copy()

    profile.update(
        count=1,
        dtype="uint8",
        nodata=UNKNOWN_LABEL,
        compress="lzw"
    )

    output_path = OUTPUT_DIR / output_name

    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(classification, 1)

    summary = {
        "width": width,
        "height": height,
        "valid_pixels": int(valid_mask.sum()),
        "unknown_pixels": int((~valid_mask).sum()),
        "class_counts": {
            crop: int((classification == code).sum())
            for crop, code in class_to_code.items()
        }
    }

    return output_path, summary


if __name__ == "__main__":

    input_file = input("Enter GeoTIFF path: ").strip().strip('"')

    output_path, summary = predict_geotiff(input_file)

    print("Classification completed:", output_path)
    print(summary)
