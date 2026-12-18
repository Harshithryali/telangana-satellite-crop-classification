
from pathlib import Path

import pandas as pd
import streamlit as st

from predict import predict_crop, SPECTRAL_FEATURES


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Telangana Crop Classification",
    page_icon="🌾",
    layout="wide"
)

st.title("🌾 Telangana Crop Classification System")

st.markdown(
    """
    **Satellite-Based Farm-Level Crop Prediction**

    Upload Sentinel-2 temporal observations to predict
    crop types using the trained GRU V2 model.
    """
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("About the Project")

st.sidebar.write(
    """
    This application uses multi-temporal Sentinel-2
    satellite observations and a Bidirectional GRU
    model to classify seven agricultural crop types.
    """
)

st.sidebar.markdown("**Model:** GRU V2")
st.sidebar.markdown("**Input features:** 17")
st.sidebar.markdown("**Maximum sequence length:** 74")
st.sidebar.markdown("**Crop classes:** 7")


# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

st.header("1. Upload Farm Satellite Data")

uploaded_file = st.file_uploader(
    "Upload Sentinel-2 temporal CSV",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        df = pd.read_csv(uploaded_file)

        required_columns = (
            ["FarmID", "acquisition_date"]
            + SPECTRAL_FEATURES
        )

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            st.error(
                f"Missing required columns: {missing_columns}"
            )
            st.stop()

        if df.empty:
            st.error("The uploaded CSV contains no observations.")
            st.stop()

        df["acquisition_date"] = pd.to_datetime(
            df["acquisition_date"],
            errors="coerce"
        )

        if df["acquisition_date"].isna().any():
            st.error("Invalid acquisition dates found.")
            st.stop()

        if df["FarmID"].isna().any():
            st.error("Some observations have no FarmID.")
            st.stop()

        st.success("CSV uploaded successfully.")

        # --------------------------------------------------
        # DATA SUMMARY
        # --------------------------------------------------

        st.header("2. Dataset Summary")

        col1, col2, col3 = st.columns(3)

        col1.metric("Total observations", len(df))

        col2.metric(
            "Unique farms",
            df["FarmID"].nunique()
        )

        col3.metric(
            "Spectral features",
            len(SPECTRAL_FEATURES)
        )

        st.subheader("Uploaded Data Preview")

        preview_df = df.drop(
            columns=["system:index", ".geo"],
            errors="ignore"
        )

        st.dataframe(
            preview_df.head(10),
            use_container_width=True,
            hide_index=True
        )

        # --------------------------------------------------
        # FARM SELECTION
        # --------------------------------------------------

        st.header("3. Select Farm")

        farm_ids = sorted(
            df["FarmID"].unique(),
            key=str
        )

        selected_farm = st.selectbox(
            "Choose a Farm ID",
            farm_ids
        )

        farm_df = df[
            df["FarmID"] == selected_farm
        ].copy()

        farm_df = farm_df.sort_values(
            "acquisition_date"
        )

        st.write(
            f"Selected farm: **{selected_farm}**"
        )

        st.write(
            f"Available observations: **{len(farm_df)}**"
        )

        # --------------------------------------------------
        # PREDICTION
        # --------------------------------------------------

        st.header("4. Crop Classification")

        if st.button(
            "Predict Crop Type",
            type="primary"
        ):

            if len(farm_df) < 1:
                st.error(
                    "This farm has no usable observations."
                )
                st.stop()

            with st.spinner("Processing temporal observations..."):

                try:
                    result = predict_crop(farm_df)

                    st.session_state["prediction_result"] = result
                    st.session_state["selected_farm"] = selected_farm

                except Exception as error:
                    st.error(
                        f"Prediction failed: {error}"
                    )

        # --------------------------------------------------
        # DISPLAY PREDICTION
        # --------------------------------------------------

        if (
            "prediction_result" in st.session_state
            and st.session_state.get("selected_farm") == selected_farm
        ):

            result = st.session_state["prediction_result"]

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

            st.subheader("Class-wise Prediction Scores")

            probabilities = pd.DataFrame({
                "Crop": list(result["probabilities"].keys()),
                "Score": list(result["probabilities"].values())
            })

            probabilities = probabilities.sort_values(
                "Score",
                ascending=False
            )

            st.bar_chart(
                probabilities.set_index("Crop")
            )

            st.dataframe(
                probabilities.style.format({
                    "Score": "{:.4f}"
                }),
                use_container_width=True
            )

        # --------------------------------------------------
        # VEGETATION INDEX VISUALIZATION
        # --------------------------------------------------

        st.divider()

        st.header("5. Vegetation Index Analysis")

        index_options = [
            "NDVI",
            "EVI",
            "NDWI",
            "SAVI"
        ]

        available_indices = [
            index
            for index in index_options
            if index in farm_df.columns
        ]

        if available_indices:

            selected_index = st.selectbox(
                "Select Vegetation Index",
                available_indices
            )

            chart_data = farm_df[
                ["acquisition_date", selected_index]
            ].copy()

            chart_data = chart_data.set_index(
                "acquisition_date"
            )

            st.line_chart(chart_data)

        else:
            st.info(
                "Vegetation index columns are unavailable."
            )

    except Exception as error:

        st.error(
            f"Unable to process the uploaded CSV: {error}"
        )

else:

    st.info(
        "Upload a farm-level Sentinel-2 temporal CSV to begin."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Regional Adaptation of STA-AgriNet | "
    "Sentinel-2 Temporal Crop Classification | GRU V2"
)
