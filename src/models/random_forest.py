from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config import load_config
from src.models.base import ModelPipeline, smote_enn_resample
from src.preprocessing.pipeline import FEATURE_COLS, build_onehot_only_preprocessor

_cfg = load_config()["models"]["random_forest"]


class RandomForestPipeline(ModelPipeline):
    name = "random_forest"

    def __init__(self, **overrides):
        self.params = {**_cfg, **overrides}
        self.preprocessor_ = None
        self.model_ = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RandomForestPipeline":
        self.preprocessor_ = build_onehot_only_preprocessor()
        Xt = self.preprocessor_.fit_transform(X[FEATURE_COLS])
        Xt_res, y_res = smote_enn_resample(Xt, y)
        self.model_ = RandomForestClassifier(n_jobs=-1, **self.params)
        self.model_.fit(Xt_res, y_res)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.preprocessor_.transform(X[FEATURE_COLS])
        return self.model_.predict_proba(Xt)[:, 1]

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model_, dir_path / "rf_final_model.pkl")
        joblib.dump(self.preprocessor_, dir_path / "rf_preprocessor.pkl")

    @classmethod
    def load(cls, dir_path: Path) -> "RandomForestPipeline":
        obj = cls()
        obj.model_ = joblib.load(dir_path / "rf_final_model.pkl")
        obj.preprocessor_ = joblib.load(dir_path / "rf_preprocessor.pkl")
        return obj
