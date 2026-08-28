from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from src.config import load_config
from src.models.base import ModelPipeline, smote_enn_resample
from src.preprocessing.pipeline import FEATURE_COLS, build_scale_onehot_preprocessor

_cfg = load_config()["models"]["svm"]


class SVMPipeline(ModelPipeline):
    name = "svm"

    def __init__(self, **overrides):
        self.params = {**_cfg, **overrides}
        self.preprocessor_ = None
        self.model_ = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SVMPipeline":
        self.preprocessor_ = build_scale_onehot_preprocessor()
        Xt = self.preprocessor_.fit_transform(X[FEATURE_COLS])
        Xt_res, y_res = smote_enn_resample(Xt, y)
        self.model_ = SVC(**self.params)
        self.model_.fit(Xt_res, y_res)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.preprocessor_.transform(X[FEATURE_COLS])
        return self.model_.predict_proba(Xt)[:, 1]

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model_, dir_path / "svm_final_model.pkl")
        joblib.dump(self.preprocessor_, dir_path / "svm_preprocessor.pkl")

    @classmethod
    def load(cls, dir_path: Path) -> "SVMPipeline":
        obj = cls()
        obj.model_ = joblib.load(dir_path / "svm_final_model.pkl")
        obj.preprocessor_ = joblib.load(dir_path / "svm_preprocessor.pkl")
        return obj
