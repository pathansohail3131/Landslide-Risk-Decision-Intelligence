"""Shared feature definitions and per-model-family preprocessing.

Design decisions (fixing audit findings):
  - LULC and lithology are NOMINAL categorical codes (land-cover / rock-type
    classes), not ordinal. The inherited notebooks fed raw integer codes
    straight into RandomForest and XGBoost, implicitly imposing a false
    ordering. Here:
      * RandomForest: one-hot encoded (sklearn RF has no native categorical
        split support).
      * XGBoost: native categorical support (`enable_categorical=True`,
        pandas `category` dtype) — correct without inflating dimensionality.
      * CatBoost: native categorical support via `cat_features` (unchanged
        from the inherited approach, which was already correct).
      * SVM / ANN: one-hot encoded (required for a distance/gradient-based
        model regardless of ordinality).
  - Category levels are fixed ONCE from the full modeling frame (not
    per-fold) so a category present in one fold/set but not another never
    causes a train/predict mismatch — this also make it safe to later score
    raster pixels whose categorical values are guaranteed to lie in the
    same known set.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config import load_config

_cfg = load_config()["data"]
FEATURE_COLS: list[str] = list(_cfg["factor_columns"])
TARGET_COL: str = _cfg["target_column"]
CATEGORICAL_COLS: list[str] = list(_cfg["categorical_columns"])
CONTINUOUS_COLS: list[str] = list(_cfg["continuous_columns"])

assert set(CATEGORICAL_COLS) | set(CONTINUOUS_COLS) == set(FEATURE_COLS)


def get_category_levels(full_model_df: pd.DataFrame) -> dict[str, list]:
    """Fixed category vocabularies, derived once from the full (train+test)
    modeling frame so every fold/split/raster-prediction call agrees.
    LULC/lithology arrive as floats from the source CSV (e.g. 10.0, -1.0)
    but are integer class codes; XGBoost's native categorical support
    rejects float category dtypes ("Category index ... has floating point
    dtype"), so levels are fixed as ints here.
    """
    return {c: sorted(int(v) for v in full_model_df[c].dropna().unique()) for c in CATEGORICAL_COLS}


def cast_native_categorical(df: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    """Return a copy with CATEGORICAL_COLS cast to int then pandas
    `category` dtype with an explicit, fixed set of categories (for
    XGBoost/CatBoost).
    """
    df = df.copy()
    for col in CATEGORICAL_COLS:
        df[col] = pd.Categorical(df[col].astype(int), categories=levels[col])
    return df


def build_scale_onehot_preprocessor() -> ColumnTransformer:
    """RobustScaler on continuous + one-hot on categorical — for SVM/ANN."""
    return ColumnTransformer(
        transformers=[
            ("continuous", RobustScaler(), CONTINUOUS_COLS),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )


def build_onehot_only_preprocessor() -> ColumnTransformer:
    """Passthrough continuous + one-hot categorical — for RandomForest
    (no scaling needed for a tree model, but categoricals must not be
    treated as ordinal integers).
    """
    return ColumnTransformer(
        transformers=[
            ("continuous", "passthrough", CONTINUOUS_COLS),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )
