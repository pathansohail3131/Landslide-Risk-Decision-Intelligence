"""Loads all 5 trained base-model pipelines + the stacking meta-learner,
keyed the same way everywhere (src.ensemble.stacking.BASE_MODEL_KEYS).
"""
from __future__ import annotations

import joblib

from src.config import get_path
from src.models.ann_model import ANNPipeline
from src.models.catboost_model import CatBoostPipeline
from src.models.random_forest import RandomForestPipeline
from src.models.svm_model import SVMPipeline
from src.models.xgboost_model import XGBoostPipeline


def load_all_pipelines(category_levels: dict[str, list]) -> dict:
    base_dir = get_path("models_base_dir")
    return {
        "rf": RandomForestPipeline.load(base_dir / "random_forest"),
        "xgb": XGBoostPipeline.load(base_dir / "xgboost", category_levels),
        "cb": CatBoostPipeline.load(base_dir / "catboost", category_levels),
        "svm": SVMPipeline.load(base_dir / "svm"),
        "ann": ANNPipeline.load(base_dir / "ann"),
    }


def load_meta_learner():
    return joblib.load(get_path("models_meta_dir") / "meta_learner_final.pkl")
