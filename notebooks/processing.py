import pandas as pd
import numpy as np

DATA_PATH = r"D:\MMDIS\data\final\training_dataset_final.csv"
df = pd.read_csv(DATA_PATH)

print("Before drop:", df.shape)

# --- Drop the 4 rows with elevation < 0 (DEM void/interpolation artifact, confirmed Day 0) ---
df = df[df["elevation"] >= 0].reset_index(drop=True)

print("After drop:", df.shape)
assert df.shape[0] == 4936, "Row count mismatch — expected 4936 after dropping 4 bad rows"

# --- Re-verify class balance survived the drop cleanly ---
print("\nLabel counts after drop:\n", df["label"].value_counts())
# all 4 dropped rows were label=0, so expect 4519 negative, 417 positive
assert df["label"].value_counts()[0] == 4519
assert df["label"].value_counts()[1] == 417

# --- Split off metadata (kept for later GIS join, NOT used in training) ---
META_COLS = ["X", "Y", "sample_id", "taluk", "slide_name"]
metadata_lookup = df[META_COLS].copy()
metadata_lookup["row_id"] = df.index  # explicit join key back to the modeling frame

metadata_lookup.to_csv(r"D:\MMDIS\models\metadata_lookup.csv", index=False)
print("\nmetadata_lookup saved:", metadata_lookup.shape)

# --- Build the modeling frame: 14 factors + label + row_id (drop raw metadata) ---
FACTOR_COLS = [
    "elevation", "slope", "aspect", "plan_curv", "profile_curv",
    "TWI", "SPI", "dist_drainage", "dist_road", "dist_fault",
    "NDVI", "LULC", "lithology", "rainfall"
]
model_df = df[FACTOR_COLS + ["label"]].copy()
model_df["row_id"] = df.index

print("\nmodel_df shape:", model_df.shape)
print("model_df columns:", list(model_df.columns))

# --- Sanity: row_id in both frames must align 1:1 ---
assert (metadata_lookup["row_id"] == model_df["row_id"]).all()
print("\nrow_id alignment check: PASSED")

model_df.to_csv(r"D:\MMDIS\models\model_df_day1.csv", index=False)
print("\nSaved model_df to D:\\MMDIS\\models\\model_df_day1.csv")