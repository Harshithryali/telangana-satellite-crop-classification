
import os
import numpy as np
import matplotlib.pyplot as plt

# Project root output directory
OUTPUT_DIR = "results/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Same held-out test set: 21 farms
models = ["Random Forest", "GRU V2"]

metrics = {
    "Accuracy": [61.90, 61.90],
    "Macro Precision": [58.50, 65.65],
    "Macro Recall": [61.90, 61.90],
    "Macro F1-score": [55.44, 56.87]
}

# 1. Performance comparison
metric_names = list(metrics.keys())
x = np.arange(len(metric_names))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

rf_values = [metrics[m][0] for m in metric_names]
gru_values = [metrics[m][1] for m in metric_names]

bars1 = ax.bar(x - width / 2, rf_values, width, label="Random Forest")
bars2 = ax.bar(x + width / 2, gru_values, width, label="GRU V2")

ax.set_title("Random Forest vs GRU V2 - Test Performance")
ax.set_ylabel("Score (%)")
ax.set_xticks(x)
ax.set_xticklabels(metric_names, rotation=10)
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

ax.bar_label(bars1, fmt="%.2f", padding=3)
ax.bar_label(bars2, fmt="%.2f", padding=3)

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "model_performance_comparison.png"),
    dpi=300
)
plt.close()

# Crop labels in the same order as the evaluation reports
crop_names = [
    "Bengal Gram", "Chillies", "Cotton",
    "Groundnut", "Maize", "Paddy", "Red Gram"
]

# 2. Random Forest confusion matrix
rf_cm = np.array([
    [3, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 2, 0],
    [0, 0, 1, 0, 0, 1, 1],
    [0, 0, 0, 3, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 3, 0],
    [1, 0, 0, 0, 0, 0, 2]
])

# 3. GRU V2 confusion matrix
gru_cm = np.array([
    [3, 0, 0, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 2, 0],
    [0, 1, 2, 0, 0, 0, 0],
    [0, 0, 0, 3, 0, 0, 0],
    [0, 0, 0, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 3, 0],
    [1, 0, 0, 0, 0, 1, 1]
])

def save_confusion_matrix(matrix, title, filename):
    fig, ax = plt.subplots(figsize=(9, 7))

    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Number of Farms")

    ax.set_xticks(np.arange(len(crop_names)))
    ax.set_yticks(np.arange(len(crop_names)))

    ax.set_xticklabels(crop_names, rotation=40, ha="right")
    ax.set_yticklabels(crop_names)

    ax.set_xlabel("Predicted Crop")
    ax.set_ylabel("Actual Crop")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]),
                    ha="center", va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=300)
    plt.close()

save_confusion_matrix(
    rf_cm,
    "Random Forest - Confusion Matrix",
    "random_forest_confusion_matrix.png"
)

save_confusion_matrix(
    gru_cm,
    "GRU V2 - Confusion Matrix",
    "gru_v2_confusion_matrix.png"
)

print("All comparison charts generated successfully.")
print("Saved in:", OUTPUT_DIR)
