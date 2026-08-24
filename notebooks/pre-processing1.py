import pandas as pd
import numpy as np

model_df = pd.read_csv(r"D:\MMDIS\models\model_df_day1.csv")

# --- Circular encode aspect ---

aspect_rad = np.deg2rad(model_df["aspect"])

model_df["aspect_sin"] = np.sin(aspect_rad)
model_df["aspect_cos"] = np.cos(aspect_rad)

# Drop the raw aspect column now that it's encoded

model_df = model_df.drop(columns=["aspect"])

# --- Sanity checks ---

print(
    "New columns present:",
    "aspect_sin" in model_df.columns,
    "aspect_cos" in model_df.columns
)

print(
    "Raw aspect dropped:",
    "aspect" not in model_df.columns
)

# Range check: both should be within [-1, 1]

print(
    "\naspect_sin range:",
    round(model_df["aspect_sin"].min(), 3),
    "to",
    round(model_df["aspect_sin"].max(), 3)
)

print(
    "aspect_cos range:",
    round(model_df["aspect_cos"].min(), 3),
    "to",
    round(model_df["aspect_cos"].max(), 3)
)

# --- Wrap-around sanity check ---
# 1 degree and 359 degrees should now be close
# in sin/cos space.

test_deg = pd.Series([1.0, 359.0])

test_rad = np.deg2rad(test_deg)

test_sin = np.sin(test_rad)
test_cos = np.cos(test_rad)

print("\nWrap-around check (1° vs 359°):")

print(
    "  sin values:",
    test_sin.round(3).tolist(),
    "-> close together:",
    abs(test_sin[0] - test_sin[1]) < 0.1
)

print(
    "  cos values:",
    test_cos.round(3).tolist(),
    "-> nearly identical:",
    abs(test_cos[0] - test_cos[1]) < 0.01
)

print("\nFinal model_df shape:", model_df.shape)

print("Final columns:", list(model_df.columns))

# Save encoded dataframe

model_df.to_csv(
    r"D:\MMDIS\models\model_df_day1.csv",
    index=False
)

print("\nOverwrote model_df_day1.csv with aspect-encoded version")