"""Data loading + the one-time quality-control step (elevation<0 drop).

This replaces the logic that used to live in notebooks/processing.py,
but reads from data/final/training_dataset_final.csv directly (config-driven
path) instead of a hardcoded D:\\MMDIS path, and is a proper importable
function instead of a script that must be run in a specific order.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import get_path, load_config

RAW_FACTOR_COLS = [
    "elevation", "slope", "aspect", "plan_curv", "profile_curv",
    "TWI", "SPI", "dist_drainage", "dist_road", "dist_fault",
    "NDVI", "LULC", "lithology", "rainfall",
]
META_COLS = ["X", "Y", "sample_id", "taluk", "slide_name"]


def load_raw_dataset() -> pd.DataFrame:
    """Load training_dataset_final.csv as-is (4,940 rows, 20 cols)."""
    path = get_path("data_final_csv")
    df = pd.read_csv(path)
    missing = set(RAW_FACTOR_COLS + META_COLS + ["label"]) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing expected columns: {sorted(missing)}")
    return df


def quality_control(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the documented, evidence-based QC steps:
      - drop rows with elevation < 0 (confirmed DEM void/interpolation artifact)
    Returns the cleaned frame plus a dict of what was dropped, for logging.
    """
    n_before = len(df)
    bad_elev = df["elevation"] < 0
    n_bad_elev = int(bad_elev.sum())
    df = df[~bad_elev].reset_index(drop=True)

    dupe_coords = df.duplicated(subset=["X", "Y"]).sum()
    dupe_rows = df.duplicated().sum()
    n_inf = int(np.isinf(df.select_dtypes(include=[np.number])).to_numpy().sum())

    report = {
        "n_before": n_before,
        "n_after": len(df),
        "dropped_negative_elevation": n_bad_elev,
        "duplicate_coord_pairs_remaining": int(dupe_coords),
        "duplicate_rows_remaining": int(dupe_rows),
        "inf_values_remaining": n_inf,
    }
    return df, report


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Circular-encode aspect (sin/cos) and log1p-transform SPI.

    aspect: raw compass bearing (0-360) is not usable directly by a model
    (1 deg and 359 deg are geometrically adjacent but numerically far apart)
    -> replaced by sin/cos, dropped afterwards. Matches notebooks/pre-processing1.py.

    SPI: raw SPI is extremely right-skewed (median ~11, max ~2.25M in the
    training data) and was fed to every model unscaled/untransformed in the
    inherited notebooks. log1p compresses the long tail; SPI is always > 0
    in this dataset so log1p is safe (no zero/negative values encountered).
    """
    cfg = load_config()
    df = df.copy()

    aspect_rad = np.deg2rad(df["aspect"])
    df["aspect_sin"] = np.sin(aspect_rad)
    df["aspect_cos"] = np.cos(aspect_rad)
    df = df.drop(columns=["aspect"])

    if cfg["data"]["spi_log_transform"]:
        if (df["SPI"] <= 0).any():
            raise ValueError("SPI has non-positive values; log1p transform would be invalid")
        df["SPI_log"] = np.log1p(df["SPI"])
        df = df.drop(columns=["SPI"])

    return df


def build_modeling_frame() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Full pipeline: raw -> QC -> feature engineering -> (modeling_df, metadata_df, qc_report).

    modeling_df: row_id + 15 model features + label (no coordinates/identifiers)
    metadata_df: row_id + X, Y, sample_id, taluk, slide_name (for spatial CV / GIS joins)
    """
    df = load_raw_dataset()
    df, qc_report = quality_control(df)
    df = df.reset_index(drop=True)
    df["row_id"] = df.index

    metadata_df = df[META_COLS + ["row_id"]].copy()

    cfg = load_config()
    feature_cols = cfg["data"]["factor_columns"]
    target_col = cfg["data"]["target_column"]

    model_df = engineer_features(df[RAW_FACTOR_COLS + [target_col, "row_id"]])
    missing_features = set(feature_cols) - set(model_df.columns)
    if missing_features:
        raise ValueError(f"Engineered frame missing configured feature columns: {missing_features}")
    model_df = model_df[["row_id"] + feature_cols + [target_col]]

    return model_df, metadata_df, qc_report


def load_locked_split() -> pd.DataFrame:
    """row_id -> {'train','test'} lookup. This is the ORIGINAL locked split
    (random_state=42, stratified 80/20, verified never touched by any prior
    tuning/training step) — reused as-is, not regenerated, so nothing that
    already depends on it is invalidated.
    """
    return pd.read_csv(get_path("split_csv"))


def get_train_test(model_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = load_locked_split()
    merged = model_df.merge(split, on="row_id", how="left")
    if merged["split"].isna().any():
        raise ValueError("Some rows in model_df have no entry in the locked split file")
    train_df = merged[merged["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    test_df = merged[merged["split"] == "test"].drop(columns=["split"]).reset_index(drop=True)
    return train_df, test_df
