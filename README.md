# Regional Adaptation and Performance Optimization of STA-AgriNet for Crop-Type Mapping Using Satellite Image Time Series

## Project Overview

This project investigates farm-level crop classification in Telangana using multi-temporal Sentinel-2 satellite imagery. It adapts temporal modelling concepts from the STA-AgriNet research framework to a regional agricultural dataset.

The system extracts spectral bands and vegetation indices from Sentinel-2 imagery, builds temporal sequences for individual farms, and compares machine learning and deep learning approaches.

## Objectives

- Develop a farm-level crop classification pipeline using Sentinel-2 time-series data.
- Extract spectral information and vegetation indices using Google Earth Engine.
- Prepare chronological temporal sequences for crop classification.
- Establish a Random Forest baseline.
- Develop and evaluate a GRU-based temporal classification model.
- Compare model performance using standard classification metrics.

## Dataset

**Data source:** Zindi Telangana Crop Health dataset  
**Satellite source:** Sentinel-2 Surface Reflectance Harmonized  
**Satellite processing:** Google Earth Engine

| Dataset characteristic | Value |
|---|---:|
| Selected farms | 140 |
| Farms with usable observations | 137 |
| Crop classes | 7 |
| Temporal observations | 3,348 |
| Spectral bands | 10 |
| Vegetation indices | 4 |

### Crop Classes

1. Bengal Gram
2. Chillies
3. Cotton
4. Groundnut
5. Maize
6. Paddy
7. Red Gram

### Extracted Features

**Spectral bands:** B2, B3, B4, B5, B6, B7, B8, B8A, B11 and B12.

**Vegetation indices:** NDVI, EVI, NDWI and SAVI.

Cloud and shadow masking was performed using the Sentinel-2 Scene Classification Layer (SCL).

## Methodology

1. Select and balance farm polygons across seven crop classes.
2. Upload farm boundaries to Google Earth Engine.
3. Extract Sentinel-2 temporal observations.
4. Apply cloud masking and daily mosaicking.
5. Calculate spectral bands and vegetation indices.
6. Audit and chronologically organize the observations.
7. Split the dataset at farm level into training, validation and test sets.
8. Train and evaluate Random Forest and GRU models.
9. Compare classification performance.

## Models

### Random Forest

A machine learning baseline using statistical temporal features, including mean, standard deviation, minimum, maximum and median values.

### GRU V2

A deep learning model that processes chronological farm-level observations using Gated Recurrent Units (GRU). It uses 17 input features, including spectral features and temporal information.

## Experimental Results

### Five-Fold Cross-Validation

| Model | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| Random Forest | 43.88% | 40.80% |
| GRU V1 | 40.54% | 38.21% |
| GRU V2 | 48.19% | 45.73% |

### Held-Out Test Results

| Metric | Random Forest | GRU V2 |
|---|---:|---:|
| Accuracy | 61.90% | 61.90% |
| Macro Precision | 58.50% | 65.65% |
| Macro Recall | 61.90% | 61.90% |
| Macro F1-score | 55.44% | 56.87% |
| Weighted F1-score | 55.44% | 56.87% |

GRU V2 achieved a slightly higher macro F1-score than Random Forest on the held-out test set.

**Note:** The test set contains only 21 farms, with three farms per crop class. Results should therefore be interpreted cautiously.

## Technology Stack

- **Programming:** Python
- **Machine Learning:** Scikit-learn
- **Deep Learning:** PyTorch
- **Geospatial Processing:** Google Earth Engine, QGIS
- **Satellite Data:** Sentinel-2
- **Data Processing:** NumPy, Pandas, GeoPandas
- **Visualization:** Matplotlib
- **Development:** VS Code, Google Colab

## Project Structure

```text
finalyrproject/
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── source_code/
│   ├── gee/
│   ├── preprocessing/
│   ├── sta_agrinet/
│   └── pastis-benchmark/
│
├── experiments/
│   ├── configs/
│   └── notebooks/
│
├── results/
│   ├── analysis/
│   ├── configs/
│   ├── figures/
│   ├── maps/
│   ├── metrics/
│   └── models/
│
├── documentation/
├── presentation/
├── research_paper/
│
├── requirements.txt
├── requirements-full.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone <your-repository-url>
cd finalyrproject
```

Create a virtual environment:

```bash
python -m venv .venv
```

Install dependencies:

```bash
pip install -r requirements.txt
```

**Note:** Deep learning training was performed using Google Colab with GPU acceleration. The local Windows environment may require separate package compatibility adjustments.

## Limitations

- Three selected farms did not produce usable cloud-free Sentinel-2 observations.
- The dataset contains a relatively small number of farms.
- Each test crop class has only three farms.
- The current implementation performs farm-level crop classification, not pixel-wise crop segmentation or acreage estimation.
- The difference between Random Forest and GRU V2 test performance is modest.

## Future Scope

- Increase the number of farm samples.
- Evaluate the model across additional agricultural seasons.
- Investigate multi-sensor temporal data fusion.
- Improve generalization across districts and crop varieties.
- Explore spatial crop mapping using pixel-level satellite data.

## Research Reference

STA-AgriNet: A Spatio-Temporal Attention Framework for Crop Type Mapping from Fused Multi-Sensor Multi-Temporal Satellite Image Time Series, IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2025.

---

**Project Status:** Experimental implementation and evaluation completed.