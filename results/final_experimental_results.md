# Final Experimental Results

## 1. Dataset Summary

- Total farms: 137
- Crop classes: 7
- Satellite data: Sentinel-2
- Spectral features: 10 bands
- Vegetation indices: NDVI, EVI, NDWI, SAVI
- Total input features: 14 spectral features
- Total observations: 3,348

Three selected farms had no usable cloud-free Sentinel-2 observations and were excluded from modelling.

## 2. Dataset Split

Farm-level stratified split:

| Dataset | Farms | Observations |
|---|---:|---:|
| Training | 95 | 2,290 |
| Validation | 21 | 517 |
| Testing | 21 | 541 |
| **Total** | **137** | **3,348** |

The test farms were kept separate from model training and selection.

## 3. Model Architecture

### Random Forest Baseline
- 14 temporal spectral features.
- Farm-level statistical aggregation.
- 71 input features.
- 300 decision trees.
- Balanced class weights.

### GRU V2
- Gated Recurrent Unit architecture.
- 17 sequence features, including temporal information.
- Chronological satellite observations.
- Train-only feature normalization.
- Padding to a sequence length of 74.

## 4. Five-Fold Cross-Validation

| Model | Mean Accuracy | Mean Macro F1 |
|---|---:|---:|
| Random Forest | 43.88% | 40.80% |
| GRU V1 | 40.54% | 38.21% |
| GRU V2 | 48.19% | 45.73% |

GRU V2 achieved the highest mean cross-validation accuracy and macro F1 among the evaluated models.

## 5. Final Test Results

| Metric | Random Forest | GRU V2 |
|---|---:|---:|
| Accuracy | 61.90% | 61.90% |
| Macro Precision | 58.50% | 65.65% |
| Macro Recall | 61.90% | 61.90% |
| Macro F1 | 55.44% | 56.87% |
| Weighted F1 | 55.44% | 56.87% |

Both models correctly classified 13 of the 21 held-out test farms.

## 6. Findings

1. GRU V2 achieved the highest mean macro F1 in five-fold cross-validation.
2. GRU V2 achieved a slightly higher macro F1 than Random Forest on the held-out test set.
3. Both models achieved the same test accuracy.
4. Chillies classification remains a major challenge.
5. Temporal information may improve crop classification compared with statistical aggregation alone, although the observed test-set difference is small.

## 7. Limitations

- The modelling dataset contains only 137 farms.
- The held-out test set contains 21 farms, with only three farms per crop class.
- Sentinel-2 observations are affected by cloud cover and farm geometry.
- Three selected farms had no usable observations after cloud masking.
- Results should be interpreted cautiously because of the small sample size.
- The current implementation performs farm-level crop classification, not pixel-level semantic segmentation.

## 8. Conclusion

The experiments demonstrate a regional adaptation of temporal satellite-based crop classification using Sentinel-2 spectral observations. GRU V2 showed the strongest overall performance across cross-validation and achieved a modest improvement in held-out macro F1 over the Random Forest baseline. Further evaluation using a larger and more geographically diverse dataset is required to establish the generalizability of the proposed approach.