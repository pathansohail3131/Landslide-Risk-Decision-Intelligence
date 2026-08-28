from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.config import load_config
from src.models.base import ModelPipeline, smote_enn_resample
from src.preprocessing.pipeline import CATEGORICAL_COLS, FEATURE_COLS, cast_native_categorical

_cfg = load_config()["models"]["catboost"]
_CAT_FEATURE_IDX = [FEATURE_COLS.index(c) for c in CATEGORICAL_COLS]


class CatBoostPipeline(ModelPipeline):
    name = "catboost"

    def __init__(self, category_levels: dict[str, list], **overrides):
        self.params = {**_cfg, **overrides}
        self.category_levels = category_levels
        self.model_: CatBoostClassifier | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "CatBoostPipeline":
        Xn = X[FEATURE_COLS].copy()
        Xn_res, y_res = smote_enn_resample(Xn, y, categorical_indices=_CAT_FEATURE_IDX)
        Xn_res = cast_native_categorical(Xn_res, self.category_levels)
        self.model_ = CatBoostClassifier(cat_features=_CAT_FEATURE_IDX, verbose=False, **self.params)
        self.model_.fit(Xn_res, y_res)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xc = cast_native_categorical(X[FEATURE_COLS], self.category_levels)
        return self.model_.predict_proba(Xc)[:, 1]

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        self.model_.save_model(str(dir_path / "cb_final_model.cbm"))

    @classmethod
    def load(cls, dir_path: Path, category_levels: dict[str, list]) -> "CatBoostPipeline":
        obj = cls(category_levels=category_levels)
        obj.model_ = CatBoostClassifier()
        obj.model_.load_model(str(dir_path / "cb_final_model.cbm"))
        return obj
