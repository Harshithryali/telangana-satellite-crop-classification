from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]

# Ensure the project root is available for package imports.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import rasterio
from rasterio.mask import mask as raster_mask
from rasterio.transform import array_bounds
import geopandas as gpd
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, box
from rasterio.features import geometry_window

from PIL import Image

from predict import predict_crop, SPECTRAL_FEATURES

from source_code.pixel_classifier.predict_geotiff import predict_geotiff
from source_code.pixel_classifier.calculate_acreage import calculate_acreage


CLASS_NAMES = {
    1: "Bengal Gram",
    2: "Chillies",
    3: "Cotton",
    4: "Groundnut",
    5: "Maize",
    6: "Paddy",
    7: "Red Gram",
}

CROP_COLORS = {
    1: "#8B4513",
    2: "#FF0000",
    3: "#FFFF00",
    4: "#00C800",
    5: "#FFA500",
    6: "#0064FF",
    7: "#800080",
}


def calculate_all_farm_acreage(raster_path, farms_gdf):
    """Calculate class areas by intersecting classified pixels with each farm."""
    records = []
    summaries = []

    with rasterio.open(raster_path) as src:
        classified = src.read(1)
        transform = src.transform
        raster_crs = src.crs
        nodata = src.nodata

    if raster_crs is None or not raster_crs.is_projected:
        raise ValueError("A projected raster CRS is required for acreage estimation.")

    farms_projected = farms_gdf.to_crs(raster_crs)
    valid_rows, valid_cols = np.where(np.isin(classified, list(CLASS_NAMES)))

    # The raster contains many masked pixels. Iterate only over classified pixels.
    pixel_geometries = []
    pixel_codes = []
    for row, col in zip(valid_rows.tolist(), valid_cols.tolist()):
        x1, y1 = transform * (col, row)
        x2, y2 = transform * (col + 1, row + 1)
        pixel_geometries.append(Polygon([
            (x1, y1), (x2, y1), (x2, y2), (x1, y2)
        ]))
        pixel_codes.append(int(classified[row, col]))

    sqm_per_acre = 4046.8564224
    for _, farm in farms_projected.iterrows():
        geometry = farm.geometry
        if geometry is None or geometry.is_empty or not geometry.is_valid:
            raise ValueError(f"Invalid geometry for FarmID {farm['FarmID']}.")

        areas = {code: 0.0 for code in CLASS_NAMES}
        counts = {code: 0 for code in CLASS_NAMES}

        for code, pixel in zip(pixel_codes, pixel_geometries):
            intersection_area = pixel.intersection(geometry).area
            if intersection_area > 0:
                areas[code] += intersection_area
                counts[code] += 1

        farm_id = str(farm["FarmID"])
        for code, crop in CLASS_NAMES.items():
            area_m2 = areas[code]
            records.append({
                "FarmID": farm_id,
                "Crop": crop,
                "Class_Code": code,
                "Pixel_Count": counts[code],
                "Area_m2": round(area_m2, 2),
                "Area_Hectares": round(area_m2 / 10000, 4),
                "Area_Acres": round(area_m2 / sqm_per_acre, 4),
            })

        total_area = sum(areas.values())
        summaries.append({
            "FarmID": farm_id,
            "Reference_Crop": str(farm.get("Crop", "Not available")),
            "Farm_Area_Hectares": round(geometry.area / 10000, 4),
            "Classified_Area_Hectares": round(total_area / 10000, 4),
            "Classified_Area_Acres": round(total_area / sqm_per_acre, 4),
        })

    return pd.DataFrame(records), pd.DataFrame(summaries)


def _class_array_to_rgb(classes):
    """Convert crop class codes to an RGB image; NoData stays transparent."""
    rgb = np.zeros((*classes.shape, 3), dtype=np.uint8)
    for code, hex_color in CROP_COLORS.items():
        rgb_color = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        rgb[classes == code] = rgb_color
    return rgb


def _class_array_to_rgba(classes):
    """Create a transparent RGBA crop map; NoData pixels remain transparent."""
    rgba = np.zeros((*classes.shape, 4), dtype=np.uint8)
    for code, hex_color in CROP_COLORS.items():
        rgb_color = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
        selected = classes == code
        rgba[selected, :3] = rgb_color
        rgba[selected, 3] = 255
    return rgba


def make_classification_map(raster_path, farms_gdf):
    """Show the clustered farms and the geographically separate farm in two panels."""
    with rasterio.open(raster_path) as src:
        classes = src.read(1)
        raster_crs = src.crs
        transform = src.transform

    farms_plot = farms_gdf.to_crs(raster_crs).copy()
    farms_plot["_farm_id"] = farms_plot["FarmID"].astype(str)
    # Stable numeric labels keep nearby farm annotations from overlapping.
    ordered_ids = sorted(farms_plot["_farm_id"].unique(), key=lambda value: int(value))
    farm_number = {farm_id: index + 1 for index, farm_id in enumerate(ordered_ids)}

    # Farm 1331821 is geographically separated from the other ten farms.
    # Keep it in a dedicated panel so the main cluster remains readable.
    separate_ids = {"1331821"}
    separate = farms_plot[farms_plot["_farm_id"].isin(separate_ids)]
    cluster = farms_plot[~farms_plot["_farm_id"].isin(separate_ids)]
    if separate.empty or cluster.empty:
        # Safe fallback if the uploaded boundary file changes.
        separate = farms_plot.iloc[0:0]
        cluster = farms_plot

    fig, axes = plt.subplots(
        1, 2, figsize=(15, 7), gridspec_kw={"width_ratios": [3.2, 1.25]}
    )
    fig.patch.set_facecolor("white")

    def draw_group(ax, group, title, label_fontsize=7):
        ax.set_facecolor("#F4F6F8")
        group.boundary.plot(ax=ax, color="#263238", linewidth=1.6, zorder=3)
        group.plot(ax=ax, facecolor="#DCE6F1", edgecolor="none", alpha=0.18, zorder=1)

        # Draw only predicted pixels intersecting the farms in this panel.
        rows, cols = np.where(np.isin(classes, list(CLASS_NAMES)))
        for row, col in zip(rows.tolist(), cols.tolist()):
            code = int(classes[row, col])
            x1, y1 = transform * (col, row)
            x2, y2 = transform * (col + 1, row + 1)
            pixel = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            for geometry in group.geometry:
                clipped = pixel.intersection(geometry)
                if clipped.is_empty or clipped.area <= 0:
                    continue
                parts = list(clipped.geoms) if clipped.geom_type == "MultiPolygon" else [clipped]
                for part in parts:
                    if part.geom_type == "Polygon":
                        x, y = part.exterior.xy
                        ax.fill(x, y, facecolor=CROP_COLORS[code], edgecolor="none", zorder=4)

        for _, farm in group.iterrows():
            point = farm.geometry.representative_point()
            number = farm_number[farm["_farm_id"]]
            ax.annotate(
                str(number), (point.x, point.y),
                ha="center", va="center", fontsize=label_fontsize + 1,
                fontweight="bold", color="white",
                bbox=dict(boxstyle="circle,pad=0.32", fc="#263238", ec="white", linewidth=0.8),
                zorder=6,
            )

        minx, miny, maxx, maxy = group.total_bounds
        pad_x = max((maxx - minx) * 0.12, 40)
        pad_y = max((maxy - miny) * 0.12, 40)
        ax.set_xlim(minx - pad_x, maxx + pad_x)
        ax.set_ylim(miny - pad_y, maxy + pad_y)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xlabel("Easting (m)")
        ax.set_ylabel("Northing (m)")
        ax.grid(alpha=0.15, linewidth=0.5)

    draw_group(axes[0], cluster, "Main cluster — 10 farms", label_fontsize=7)
    if not separate.empty:
        draw_group(axes[1], separate, "Separate location — Farm 1331821", label_fontsize=8)
    else:
        axes[1].axis("off")

    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=CROP_COLORS[code], edgecolor="none", label=crop)
        for code, crop in CLASS_NAMES.items()
    ]
    fig.legend(
        handles=legend_handles, title="Predicted crop classes",
        loc="lower center", ncol=4, frameon=True, bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle("Regional Farm Location and Crop Classification Map", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    return fig


def make_farm_classification_map(raster_path, farm_row):
    """Render each predicted pixel as its exact intersection with the farm polygon."""
    farm_geometry = farm_row.geometry

    with rasterio.open(raster_path) as src:
        # Farm geometries passed to this function must already use the raster CRS.
        window = geometry_window(src, [farm_geometry.__geo_interface__])
        class_window = src.read(1, window=window)
        transform = src.window_transform(window)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_facecolor("#F2F4F7")
    valid_pixel_count = 0

    # Intersect each classified 20 m pixel with the actual farm polygon.
    # This draws only the portion inside the boundary, not the full square.
    rows, cols = np.where(np.isin(class_window, list(CLASS_NAMES)))
    for row, col in zip(rows.tolist(), cols.tolist()):
        code = int(class_window[row, col])
        x1, y1 = transform * (col, row)
        x2, y2 = transform * (col + 1, row + 1)
        pixel_geometry = box(min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
        clipped_geometry = pixel_geometry.intersection(farm_geometry)

        if clipped_geometry.is_empty or clipped_geometry.area <= 0:
            continue

        valid_pixel_count += 1
        geometries = (
            list(clipped_geometry.geoms)
            if clipped_geometry.geom_type == "MultiPolygon"
            else [clipped_geometry]
        )
        for part in geometries:
            if part.geom_type != "Polygon":
                continue
            x, y = part.exterior.xy
            ax.fill(x, y, facecolor=CROP_COLORS[code], edgecolor="none")

    # Draw the exact farm boundary above the clipped prediction shapes.
    if farm_geometry.geom_type == "Polygon":
        x, y = farm_geometry.exterior.xy
        ax.plot(x, y, color="#202020", linewidth=1.8)
    elif farm_geometry.geom_type == "MultiPolygon":
        for polygon in farm_geometry.geoms:
            x, y = polygon.exterior.xy
            ax.plot(x, y, color="#202020", linewidth=1.8)

    minx, miny, maxx, maxy = farm_geometry.bounds
    pad_x = max((maxx - minx) * 0.08, 5)
    pad_y = max((maxy - miny) * 0.08, 5)
    ax.set_xlim(minx - pad_x, maxx + pad_x)
    ax.set_ylim(miny - pad_y, maxy + pad_y)

    crop = str(farm_row.get("Crop", "Reference crop unavailable"))
    ax.set_title(f"Farm {farm_row['FarmID']} | Reference: {crop}", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig, valid_pixel_count


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Crop Classification",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Crop Classification System")

st.markdown(
    """
    **Satellite-Based Crop Classification and Acreage Estimation**

    Farm-level temporal prediction using GRU V2 and
    pixel-level Sentinel-2 classification using Random Forest.
    """
)

st.divider()


# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("About the Project")

st.sidebar.write(
    """
    This system uses Sentinel-2 satellite observations
    to classify seven agricultural crop types.

    It includes temporal farm-level prediction and
    pixel-level GeoTIFF classification.
    """
)

st.sidebar.markdown("**Farm-level model:** GRU V2")
st.sidebar.markdown("**Pixel-level model:** Random Forest")
st.sidebar.markdown("**Crop classes:** 7")
st.sidebar.markdown("**Pixel resolution:** 20 metres")


# ==================================================
# TABS
# ==================================================

tab1, tab2 = st.tabs([
    "Farm-Level Prediction",
    "Satellite Image Classification"
])


# ==================================================
# TAB 1: GRU V2 FARM-LEVEL PREDICTION
# ==================================================

with tab1:

    st.header("Farm-Level Crop Prediction")

    uploaded_file = st.file_uploader(
        "Upload Sentinel-2 temporal CSV",
        type=["csv"],
        key="temporal_csv"
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            required_columns = (
                ["FarmID", "acquisition_date"]
                + SPECTRAL_FEATURES
            )

            missing_columns = [
                col for col in required_columns
                if col not in df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing columns: {missing_columns}"
                )

                st.stop()

            if df.empty:

                st.error(
                    "CSV contains no observations."
                )

                st.stop()

            df["acquisition_date"] = pd.to_datetime(
                df["acquisition_date"],
                errors="coerce"
            )

            if df["acquisition_date"].isna().any():

                st.error(
                    "Invalid acquisition dates found."
                )

                st.stop()

            if df["FarmID"].isna().any():

                st.error(
                    "Missing FarmID values found."
                )

                st.stop()

            st.success(
                "CSV uploaded successfully."
            )

            # Dataset summary

            st.subheader("Dataset Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Observations",
                len(df)
            )

            col2.metric(
                "Unique farms",
                df["FarmID"].nunique()
            )

            col3.metric(
                "Spectral features",
                len(SPECTRAL_FEATURES)
            )

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                df.head(10),
                use_container_width=True,
                hide_index=True
            )

            # Farm selection

            st.subheader("Select Farm")

            farm_ids = sorted(
                df["FarmID"].unique(),
                key=str
            )

            selected_farm = st.selectbox(
                "Choose Farm ID",
                farm_ids,
                key="selected_gru_farm"
            )

            farm_df = df[
                df["FarmID"] == selected_farm
            ].copy()

            farm_df = farm_df.sort_values(
                "acquisition_date"
            )

            st.write(
                f"Selected Farm: **{selected_farm}**"
            )

            st.write(
                f"Available observations: **{len(farm_df)}**"
            )

            # GRU prediction

            st.subheader("Crop Classification")

            if st.button(
                "Predict Crop Type",
                type="primary",
                key="gru_predict"
            ):

                if len(farm_df) < 1:

                    st.error(
                        "No usable observations available."
                    )

                    st.stop()

                with st.spinner(
                    "Running GRU V2 prediction..."
                ):

                    result = predict_crop(farm_df)

                    st.session_state["gru_result"] = result
                    st.session_state["gru_farm"] = selected_farm

            # Prediction result

            if (
                "gru_result" in st.session_state
                and st.session_state.get("gru_farm") == selected_farm
            ):

                result = st.session_state["gru_result"]

                st.subheader("Prediction Result")

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Crop",
                    result["predicted_crop"]
                )

                col2.metric(
                    "Model Confidence",
                    f'{result["confidence"] * 100:.2f}%'
                )

                probabilities = pd.DataFrame({
                    "Crop": list(
                        result["probabilities"].keys()
                    ),
                    "Score": list(
                        result["probabilities"].values()
                    )
                }).sort_values(
                    "Score",
                    ascending=False
                )

                st.subheader(
                    "Class-wise Prediction Scores"
                )

                st.bar_chart(
                    probabilities.set_index("Crop")
                )

                st.dataframe(
                    probabilities,
                    use_container_width=True,
                    hide_index=True
                )

            # Vegetation index analysis

            st.divider()

            st.subheader(
                "Vegetation Index Analysis"
            )

            indices = [
                index
                for index in ["NDVI", "EVI", "NDWI", "SAVI"]
                if index in farm_df.columns
            ]

            if indices:

                selected_index = st.selectbox(
                    "Select Vegetation Index",
                    indices,
                    key="gru_index"
                )

                chart = farm_df[
                    ["acquisition_date", selected_index]
                ].set_index(
                    "acquisition_date"
                )

                st.line_chart(chart)

            else:

                st.info(
                    "Vegetation index columns are unavailable."
                )

        except Exception as error:

            st.error(
                f"Unable to process CSV: {error}"
            )

    else:

        st.info(
            "Upload a temporal Sentinel-2 CSV to use GRU V2."
        )


# ==================================================
# TAB 2: GEOTIFF PIXEL-LEVEL CLASSIFICATION
# ==================================================

with tab2:

    st.header("Sentinel-2 Pixel-Level Classification")

    st.markdown(
        """
        Upload a compatible Sentinel-2 seasonal median GeoTIFF to generate
        a seven-class crop map and estimate crop-wise acreage inside the
        selected farm boundary.
        """
    )

    st.warning(
        "Supported inputs: 10-band raw spectral reflectance (scaled by the "
        "preprocessor) or 14-band preprocessed data (10 spectral bands + "
        "NDVI, EVI, NDWI and SAVI). Use a seasonal composite, not a single-date image."
    )

    uploaded_tiff = st.file_uploader(
        "Upload Sentinel-2 GeoTIFF",
        type=["tif", "tiff"],
        key="geotiff_upload"
    )

    # Load farm boundaries for acreage clipping.
    farm_file = ROOT / "datasets" / "processed" / "compact_multicrop_farms.geojson"

    if not farm_file.exists():
        st.error(f"Farm boundary file not found: {farm_file}")
        st.stop()

    try:
        farm_gdf = gpd.read_file(farm_file)
        if "FarmID" not in farm_gdf.columns:
            st.error("Farm boundary file does not contain a FarmID column.")
            st.stop()

        farm_gdf["FarmID"] = farm_gdf["FarmID"].astype(str)
        farm_ids = sorted(farm_gdf["FarmID"].dropna().unique().tolist())

        preferred_farm = "1331821"
        default_index = farm_ids.index(preferred_farm) if preferred_farm in farm_ids else 0
        selected_farm_id = st.selectbox(
            "Select the farm boundary matching your GeoTIFF",
            farm_ids,
            index=default_index,
            key="selected_pixel_farm"
        )

        selected_farm_row = farm_gdf[
            farm_gdf["FarmID"] == selected_farm_id
        ].iloc[0]
        farm_crop = str(selected_farm_row.get("Crop", "Not available"))
        farm_district = str(selected_farm_row.get("District", "Not available"))
        st.caption(
            f"Selected Farm ID: {selected_farm_id} | "
            f"Reference crop: {farm_crop} | District: {farm_district}. "
            "Make sure this boundary corresponds to the uploaded raster."
        )

    except Exception as error:
        st.error(f"Unable to load farm boundaries: {error}")
        st.stop()

    if uploaded_tiff is not None:

        temporary_path = None
        upload_signature = f"{uploaded_tiff.name}:{len(uploaded_tiff.getvalue())}"

        try:
            with tempfile.NamedTemporaryFile(suffix=".tif", delete=False) as temporary_file:
                temporary_file.write(uploaded_tiff.getvalue())
                temporary_path = Path(temporary_file.name)

            with rasterio.open(temporary_path) as src:
                st.subheader("Input Raster Information")
                col1, col2, col3 = st.columns(3)
                col1.metric("Width", src.width)
                col2.metric("Height", src.height)
                col3.metric("Bands", src.count)
                st.write("CRS:", src.crs)
                st.write("Resolution:", src.res)

                spectral_bands = [
                    "B2", "B3", "B4", "B5", "B6",
                    "B7", "B8", "B8A", "B11", "B12"
                ]
                full_bands = spectral_bands + ["NDVI", "EVI", "NDWI", "SAVI"]

                if src.count == 10:
                    expected_bands = spectral_bands
                elif src.count == 14:
                    expected_bands = full_bands
                else:
                    st.error(
                        f"Unsupported band count: {src.count}. "
                        "The raster must contain either 10 or 14 bands."
                    )
                    st.stop()

                if src.crs is None or not src.crs.is_projected:
                    st.error("A projected CRS is required for acreage estimation.")
                    st.stop()

                if list(src.descriptions) != expected_bands:
                    st.error(
                        "Band descriptions or order do not match the expected "
                        f"{src.count}-band Sentinel-2 configuration. Expected: {expected_bands}"
                    )
                    st.stop()

            st.info(
                f"Input validated: {len(expected_bands)} bands. "
                f"Acreage will be clipped to Farm ID {selected_farm_id}."
            )

            if st.button(
                "Run Crop Classification",
                type="primary",
                key="pixel_predict"
            ):
                with st.spinner("Classifying pixels and calculating acreage for all 11 farms..."):
                    output_path, prediction_summary = predict_geotiff(
                        temporary_path,
                        output_name="streamlit_crop_classification.tif"
                    )

                    acreage_all, farm_summaries = calculate_all_farm_acreage(
                        output_path,
                        farm_gdf
                    )

                    st.session_state["pixel_output"] = str(output_path)
                    st.session_state["pixel_summary"] = prediction_summary
                    st.session_state["acreage_all"] = acreage_all
                    st.session_state["farm_summaries"] = farm_summaries
                    st.session_state["pixel_upload_signature"] = upload_signature

            results_match = (
                st.session_state.get("pixel_upload_signature") == upload_signature
                and "pixel_output" in st.session_state
            )

            if results_match:
                output_path = Path(st.session_state["pixel_output"])

                if output_path.exists():
                    prediction_summary = st.session_state["pixel_summary"]
                    acreage_all = st.session_state["acreage_all"]
                    farm_summaries = st.session_state["farm_summaries"]

                    st.success("Classification and 11-farm acreage estimation completed!")
                    st.subheader("Classification Summary")

                    col1, col2, col3 = st.columns(3)
                    col1.metric("Valid predicted pixels", prediction_summary["valid_pixels"])
                    col2.metric("Farm boundaries", len(farm_gdf))
                    total_acres = farm_summaries["Classified_Area_Acres"].sum()
                    col3.metric("Classified area", f"{total_acres:.4f} acres")

                    st.caption(
                        "Predicted pixel areas are intersected with the 11 selected farm polygons. "
                        "Crop names below represent Random Forest predictions, not independently "
                        "verified ground-truth labels."
                    )

                    st.subheader("Regional Crop Classification Map")
                    st.caption(
                        "Numbered markers identify the farm locations. Coloured patches show Random Forest "
                        "predictions where valid satellite pixels exist. Use the index below to match each "
                        "number with its Farm ID and reference crop; individual maps provide the closer view."
                    )
                    fig = make_classification_map(output_path, farm_gdf)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)
                    farm_index = farm_gdf[["FarmID"]].copy()
                    crop_column = "Crop" if "Crop" in farm_gdf.columns else "Reference_Crop"
                    farm_index["Reference crop"] = farm_gdf[crop_column].astype(str).values
                    farm_index["Map marker"] = range(1, len(farm_index) + 1)
                    farm_index["FarmID"] = farm_index["FarmID"].astype(str)
                    farm_index = farm_index.sort_values("FarmID", key=lambda values: values.astype(int))
                    farm_index["Map marker"] = range(1, len(farm_index) + 1)
                    st.markdown("**Regional map farm index**")
                    st.dataframe(
                        farm_index[["Map marker", "FarmID", "Reference crop"]],
                        hide_index=True, use_container_width=True
                    )

                    st.subheader("Individual Farm Classification Maps")
                    st.caption(
                        "Each panel shows only predicted pixels inside its farm boundary. "
                        "Transparent areas indicate NoData or locations outside the farm."
                    )
                    with rasterio.open(output_path) as classified_src:
                        classified_crs = classified_src.crs
                    farms_in_raster_crs = farm_gdf.to_crs(classified_crs)
                    map_columns = st.columns(3)
                    for farm_index, (_, farm_row) in enumerate(
                        farms_in_raster_crs.iterrows()
                    ):
                        with map_columns[farm_index % 3]:
                            farm_fig, farm_valid_pixels = make_farm_classification_map(
                                output_path, farm_row
                            )
                            st.pyplot(farm_fig, use_container_width=True)
                            plt.close(farm_fig)
                            st.caption(f"Valid predicted pixels: {farm_valid_pixels}")

                    st.markdown("**Predicted crop legend**")
                    legend_cols = st.columns(4)
                    for index, (code, crop) in enumerate(CLASS_NAMES.items()):
                        with legend_cols[index % 4]:
                            st.markdown(
                                f'<span style="color:{CROP_COLORS[code]};font-size:20px">■</span> {crop}',
                                unsafe_allow_html=True
                            )

                    st.divider()
                    st.subheader("Crop-Wise Acreage Across All 11 Farms")
                    crop_summary = (
                        acreage_all.groupby(["Crop", "Class_Code"], as_index=False)
                        .agg(
                            Pixel_Count=("Pixel_Count", "sum"),
                            Area_Hectares=("Area_Hectares", "sum"),
                            Area_Acres=("Area_Acres", "sum"),
                        )
                    )
                    crop_summary = crop_summary.sort_values("Class_Code")
                    st.dataframe(crop_summary, use_container_width=True, hide_index=True)
                    # Use an explicit Matplotlib bar chart so all seven
                    # crop categories (including small areas) remain visible.
                    chart_fig, chart_ax = plt.subplots(figsize=(11, 4.5))
                    bars = chart_ax.bar(
                        crop_summary["Crop"],
                        crop_summary["Area_Acres"],
                        color=[CROP_COLORS[int(code)] for code in crop_summary["Class_Code"]]
                    )
                    chart_ax.set_title("Predicted Crop Area by Crop Type")
                    chart_ax.set_ylabel("Area (acres)")
                    chart_ax.set_xlabel("Crop type")
                    chart_ax.tick_params(axis="x", rotation=25)
                    chart_ax.grid(axis="y", alpha=0.25)
                    chart_ax.set_axisbelow(True)
                    for bar in bars:
                        height = bar.get_height()
                        chart_ax.annotate(
                            f"{height:.2f}",
                            (bar.get_x() + bar.get_width() / 2, height),
                            xytext=(0, 4), textcoords="offset points",
                            ha="center", va="bottom", fontsize=8
                        )
                    chart_fig.tight_layout()
                    st.pyplot(chart_fig, use_container_width=True)
                    plt.close(chart_fig)

                    st.subheader("Farm-Wise Area Summary")
                    st.dataframe(farm_summaries, use_container_width=True, hide_index=True)

                    selected_farm_acreage = acreage_all[
                        acreage_all["FarmID"] == selected_farm_id
                    ]
                    st.subheader(f"Crop Predictions for Farm {selected_farm_id}")
                    st.dataframe(
                        selected_farm_acreage,
                        use_container_width=True,
                        hide_index=True
                    )

                    acreage_csv = acreage_all.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download All-Farm Acreage CSV",
                        data=acreage_csv,
                        file_name="multicrop_11_farms_acreage.csv",
                        mime="text/csv"
                    )

                    summary_csv = farm_summaries.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "Download Farm Summary CSV",
                        data=summary_csv,
                        file_name="multicrop_11_farms_summary.csv",
                        mime="text/csv"
                    )

                    with open(output_path, "rb") as raster_file:
                        st.download_button(
                            "Download Classified GeoTIFF",
                            data=raster_file,
                            file_name="multicrop_11_farms_classified.tif",
                            mime="image/tiff"
                        )
                else:
                    st.error("The classified output raster could not be found. Run classification again.")

        except Exception as error:
            st.error(f"GeoTIFF processing failed: {error}")

        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink(missing_ok=True)

    else:
        st.info(
            "Upload a compatible Sentinel-2 GeoTIFF to begin pixel-level crop classification."
        )

# ==================================================
# FOOTER
# ==================================================

st.divider()

st.caption(
    "Regional Adaptation of STA-AgriNet | "
    "Sentinel-2 Crop Classification | "
    "GRU V2 + Random Forest"
)
