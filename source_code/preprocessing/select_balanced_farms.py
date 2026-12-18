from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = (
    ROOT / "results" / "analysis" / "zindi"
    / "zindi_farm_geometry_inspection.csv"
)

OUTPUT = ROOT / "datasets" / "processed"
OUTPUT.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_CROP = 20
RANDOM_SEED = 42

df = pd.read_csv(INPUT)

df["SDate"] = pd.to_datetime(df["SDate"], errors="coerce")
df["HDate"] = pd.to_datetime(df["HDate"], errors="coerce")

df["Crop_Duration_Days"] = (
    df["HDate"] - df["SDate"]
).dt.days

# Apply pilot selection filters
eligible = df[
    (df["Geometry_Valid"] == True)
    & (df["Area_Hectares"] >= 0.1)
    & (df["Crop_Duration_Days"] > 0)
    & (df["Crop_Duration_Days"] <= 365)
].copy()

# Reproducible random ordering
eligible = eligible.sample(
    frac=1,
    random_state=RANDOM_SEED
)

selected_groups = []

# Select farms from each crop, distributing them
# across districts as evenly as available records allow.

for crop in sorted(eligible["Crop"].unique()):

    crop_data = eligible[eligible["Crop"] == crop]

    # Calculate proportional samples per district
    district_groups = []

    for district, group in crop_data.groupby("District"):
        district_groups.append(
            group.sample(
                frac=1,
                random_state=RANDOM_SEED
            )
        )

    # Round-robin selection across districts
    selected_rows = []

    for position in range(len(crop_data)):
        for group in district_groups:
            if position < len(group):
                selected_rows.append(group.iloc[position])

            if len(selected_rows) == SAMPLES_PER_CROP:
                break

        if len(selected_rows) == SAMPLES_PER_CROP:
            break

    selected = pd.DataFrame(selected_rows)

    # Fill any remaining slots if necessary
    if len(selected) < SAMPLES_PER_CROP:
        remaining = crop_data[
            ~crop_data["FarmID"].isin(selected["FarmID"])
        ]

        extra = remaining.sample(
            n=SAMPLES_PER_CROP - len(selected),
            random_state=RANDOM_SEED
        )

        selected = pd.concat(
            [selected, extra],
            ignore_index=True
        )
    # Adjust to exactly 20 farms per crop
    selected = selected.drop_duplicates("FarmID")

    if len(selected) > SAMPLES_PER_CROP:
        selected = selected.sample(
            n=SAMPLES_PER_CROP,
            random_state=RANDOM_SEED
        )

    elif len(selected) < SAMPLES_PER_CROP:
        remaining = crop_data[
            ~crop_data["FarmID"].isin(selected["FarmID"])
        ]

        extra = remaining.sample(
            n=SAMPLES_PER_CROP - len(selected),
            random_state=RANDOM_SEED
        )

        selected = pd.concat([selected, extra])

    selected_groups.append(selected)

final_df = pd.concat(selected_groups, ignore_index=True)

# Save selected farms
final_df.to_csv(
    OUTPUT / "telangana_balanced_140_farms.csv",
    index=False
)

# Save selection summary
summary = final_df.groupby("Crop").agg(
    Farm_Count=("FarmID", "count"),
    District_Count=("District", "nunique"),
    Median_Area_Ha=("Area_Hectares", "median")
)

summary.to_csv(
    OUTPUT / "telangana_balanced_farm_summary.csv"
)

print("\n========== BALANCED FARM SELECTION ==========")
print("Total selected farms:", len(final_df))
print("\nCrop distribution:")
print(final_df["Crop"].value_counts().sort_index())

print("\nDistrict distribution:")
print(pd.crosstab(final_df["District"], final_df["Crop"]))

print("\nSaved:")
print(OUTPUT / "telangana_balanced_140_farms.csv")
print(OUTPUT / "telangana_balanced_farm_summary.csv")
