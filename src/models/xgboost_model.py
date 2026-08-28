from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.config import load_config
from src.models.base import ModelPipeline, smote_enn_resample
from src.preprocessing.pipeline import CATEGORICAL_COLS, FEATURE_COLS, cast_native_categorical

_CAT_FEATURE_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_COLS]

_cfg = load_config()["models"]["xgboost"]


class XGBoostPipeline(ModelPipeline):
    """Native categorical support (pandas `category` dtype,
    enable_categorical=True) instead of the inherited notebooks' raw
    integer LULC/lithology codes, which implicitly imposed a false
    ordinal structure on nominal classes. SMOTE-ENN is applied on the
    numeric-coded columns BEFORE the category-dtype cast (SMOTE's k-NN
    interpolation needs numeric input); the resampled frame is then cast
    to category dtype using the fixed, globally-derived category levels
    before fitting.
    """

    name = "xgboost"

    def __init__(self, category_levels: dict[str, list], **overrides):
        self.params = {**_cfg, **overrides}
        self.category_levels = category_levels
        self.model_: xgb.XGBClassifier | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "XGBoostPipeline":
        Xn = X[FEATURE_COLS].copy()
        Xn_res, y_res = smote_enn_resample(Xn, y, categorical_indices=_CAT_FEATURE_IDX)
        Xn_res = cast_native_categorical(Xn_res, self.category_levels)
        self.model_ = xgb.XGBClassifier(
            eval_metric="logloss",
            enable_categorical=True,
            tree_method="hist",
            n_jobs=-1,
            **self.params,
        )
        self.model_.fit(Xn_res, y_res)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xc = cast_native_categorical(X[FEATURE_COLS], self.category_levels)
        return self.model_.predict_proba(Xc)[:, 1]

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        self.model_.save_model(str(dir_path / "xgb_final_model.json"))

    @classmethod
    def load(cls, dir_path: Path, category_levels: dict[str, list]) -> "XGBoostPipeline":
        obj = cls(category_levels=category_levels)
        obj.model_ = xgb.XGBClassifier(enable_categorical=True, tree_method="hist")
        obj.model_.load_model(str(dir_path / "xgb_final_model.json"))
        return obj
