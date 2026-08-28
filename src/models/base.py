"""Shared model-pipeline interface + the generic CV/OOF runner used for
every base model, under both stratified and spatial CV.

Every ModelPipeline subclass implements:
  fit(X_df, y)              -- fits preprocessing (if any) + SMOTE-ENN
                                resampling + the underlying estimator, all
                                using ONLY the data passed in (never global
                                state), so it is safe to call fresh inside
                                each CV fold.
  predict_proba(X_df) -> np.ndarray of P(class=1)
  save(dir_path) / classmethod load(dir_path)

SMOTE-ENN is applied inside fit(), after preprocessing/transform, on
whatever data was passed to fit() — meaning when fit() is called from
inside a CV loop with only the fold's training rows, SMOTE-ENN only ever
touches that fold's training rows (never the fold's validation rows, and
never the locked test set, which is untouched until final evaluation).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTENC
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.preprocessing.pipeline import FEATURE_COLS

RANDOM_STATE = load_config()["project"]["random_state"]


class ModelPipeline:
    name: str = "base"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ModelPipeline":
        raise NotImplementedError

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def save(self, dir_path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, dir_path: Path) -> "ModelPipeline":
        raise NotImplementedError


def smote_enn_resample(X, y, random_state: int = RANDOM_STATE, categorical_indices: list[int] | None = None):
    """Fresh SMOTEENN instance every call — never reused/fit across folds.

    When `categorical_indices` is given (XGBoost/CatBoost's native-
    categorical columns), the oversampling step uses SMOTENC instead of
    plain SMOTE. Plain SMOTE linearly interpolates ALL columns between
    neighbours, including nominal category codes — e.g. LULC=40 and
    LULC=50 could interpolate to 47.3, which isn't a real land-cover
    class and isn't even a value XGBoost/CatBoost's categorical handling
    recognises (found via a crash: CatBoost rejects it outright as NaN;
    XGBoost silently treats it as a missing value, which is scientifically
    just as wrong, only quieter about it). SMOTENC instead samples
    categorical columns from the neighbourhood's existing category values,
    so every synthetic row's LULC/lithology is a real, valid class.
    """
    if categorical_indices:
        smote = SMOTENC(categorical_features=categorical_indices, random_state=random_state)
        sme = SMOTEENN(random_state=random_state, smote=smote)
    else:
        sme = SMOTEENN(random_state=random_state)
    return sme.fit_resample(X, y)


def run_cv(
    pipeline_factory,
    train_df: pd.DataFrame,
    cv_splitter,
    groups: np.ndarray | None = None,
    target_col: str = "label",
) -> tuple[np.ndarray, list[dict]]:
    """Runs one CV scheme (stratified OR spatial — determined entirely by
    which `cv_splitter` is passed in) and returns out-of-fold predictions
    plus per-fold metrics. `pipeline_factory()` must return a brand-new,
    unfitted ModelPipeline instance each call (no state carried between
    folds).
    """
    X = train_df[FEATURE_COLS].reset_index(drop=True)
    y = train_df[target_col].to_numpy()

    oof_preds = np.full(len(y), np.nan)
    fold_metrics = []

    split_iter = cv_splitter.split(X, y, groups=groups) if groups is not None else cv_splitter.split(X, y)
    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        X_fold_train, X_fold_val = X.iloc[train_idx], X.iloc[val_idx]
        y_fold_train, y_fold_val = y[train_idx], y[val_idx]

        pipe = pipeline_factory()
        pipe.fit(X_fold_train, y_fold_train)
        val_probs = pipe.predict_proba(X_fold_val)
        oof_preds[val_idx] = val_probs

        fold_auc = roc_auc_score(y_fold_val, val_probs) if len(np.unique(y_fold_val)) > 1 else float("nan")
        fold_metrics.append({
            "fold": fold_idx,
            "n_train": int(len(train_idx)),
            "n_val": int(len(val_idx)),
            "val_pos_rate": float(y_fold_val.mean()),
            "val_auc": float(fold_auc),
        })

    if np.isnan(oof_preds).any():
        raise RuntimeError("Some rows never received an OOF prediction — CV splitter left gaps")
    return oof_preds, fold_metrics


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
