
import numpy as np
import rasterio


SPECTRAL_BANDS = [
    "B2", "B3", "B4", "B5", "B6",
    "B7", "B8", "B8A", "B11", "B12"
]

INDEX_BANDS = ["NDVI", "EVI", "NDWI", "SAVI"]

FEATURES = SPECTRAL_BANDS + INDEX_BANDS


def calculate_indices(bands):
    """Calculate indices using the GEE training-data formulas."""

    blue = bands["B2"]
    green = bands["B3"]
    red = bands["B4"]
    nir = bands["B8"]

    with np.errstate(divide="ignore", invalid="ignore"):

        ndvi = (nir - red) / (nir + red)

        evi = (
            2.5 * (nir - red)
            / (nir + 6 * red - 7.5 * blue + 1)
        )

        ndwi = (green - nir) / (green + nir)

        savi = (
            1.5 * (nir - red)
            / (nir + red + 0.5)
        )

    return {
        "NDVI": ndvi,
        "EVI": evi,
        "NDWI": ndwi,
        "SAVI": savi
    }


def load_geotiff(path, reflectance_scale=0.0001):
    """
    Load either:
      - 10 raw spectral bands, or
      - 14 preprocessed bands from the GEE export.

    The 14-band input is already scaled and includes
    the four vegetation indices. It must not be scaled again.
    """

    with rasterio.open(path) as src:

        if src.count not in (10, 14):
            raise ValueError(
                f"Expected 10 or 14 bands, found {src.count}."
            )

        if src.crs is None:
            raise ValueError("GeoTIFF has no CRS information.")

        descriptions = list(src.descriptions)

        if all(descriptions):
            expected = (
                SPECTRAL_BANDS
                if src.count == 10
                else FEATURES
            )

            if descriptions != expected:
                raise ValueError(
                    "Unexpected band order.\n"
                    f"Expected: {expected}\n"
                    f"Found: {descriptions}"
                )

        raw = src.read().astype(np.float32)

        profile = src.profile.copy()
        transform = src.transform
        crs = src.crs
        nodata = src.nodata
        height = src.height
        width = src.width

        # Identify pixels with valid source values.
        source_valid = np.all(
            np.isfinite(raw),
            axis=0
        )

        if nodata is not None:
            source_valid &= np.all(
                raw != nodata,
                axis=0
            )

    if raw.shape[0] == 14:

        # GEE exported scaled reflectance and indices.
        feature_cube = raw

    else:

        # Raw 10-band input: apply Sentinel-2 scaling.
        raw *= reflectance_scale

        bands = {
            name: raw[index]
            for index, name in enumerate(SPECTRAL_BANDS)
        }

        indices = calculate_indices(bands)

        feature_arrays = [
            bands[name] for name in SPECTRAL_BANDS
        ] + [
            indices[name] for name in INDEX_BANDS
        ]

        feature_cube = np.stack(
            feature_arrays,
            axis=0
        )

    # All 14 model features must be finite.
    valid_mask = (
        source_valid
        & np.all(np.isfinite(feature_cube), axis=0)
    )

    # Convert to (valid_pixels, 14_features).
    X = feature_cube.reshape(14, -1).T

    valid_flat = valid_mask.reshape(-1)

    X_valid = X[valid_flat]

    metadata = {
        "height": height,
        "width": width,
        "transform": transform,
        "crs": crs,
        "profile": profile,
        "valid_mask": valid_mask
    }

    return X_valid, metadata
