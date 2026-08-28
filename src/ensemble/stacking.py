"""Stacking meta-learner (Logistic Regression) + probability calibration
investigation.

Meta-features are the 5 base models' STRATIFIED-CV out-of-fold predictions
(models/oof/*_oof_train_stratified.csv) — never the spatial-CV OOF (kept
as a separate generalization diagnostic, see scripts/train_models.py) and
never in-sample/full-training predictions, which would leak each base
model's memorization of its own training rows into the meta-learner.

Calibration: CalibratedClassifierCV(method=..., cv=5) wraps the meta-
learner in a nested CV — for each of 5 outer folds it fits an inner
5-fold-calibrated copy on the other 4, so the OOF calibrated probabilities
used to compare methods are honest (no row's own label was used, directly
or indirectly, to calibrate its own prediction). Platt ("sigmoid") and
isotonic calibration are each compared against the raw meta-learner via
Brier score; calibration is only adopted if it improves Brier score by a
real margin. This whole comparison happens entirely within the training
set — the locked test set is touched exactly once, at the very end.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from src.config import get_path, load_config

RANDOM_STATE = load_config()["project"]["random_state"]
BASE_MODEL_KEYS = ["rf", "xgb", "cb", "svm", "ann"]


def load_oof_features(split_kind: str = "stratified") -> pd.DataFrame:
    """Merge all 5 base models' OOF predictions (one CV scheme) into one
    row_id-indexed feature frame.
    """
    oof_dir = get_path("models_oof_dir")
    frames = []
    for key in BASE_MODEL_KEYS:
        df = pd.read_csv(oof_dir / f"{key}_oof_train_{split_kind}.csv")
        frames.append(df)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="row_id", how="inner")
    return merged


def load_test_features() -> pd.DataFrame:
    oof_dir = get_path("models_oof_dir")
    frames = []
    for key in BASE_MODEL_KEYS:
        df = pd.read_csv(oof_dir / f"{key}_test_pred.csv")
        frames.append(df)
    merged = frames[0]
    for f in frames[1:]:
        merged = merged.merge(f, on="row_id", how="inner")
    return merged


def tune_meta_learner_C(X: np.ndarray, y: np.ndarray) -> float:
    grid = GridSearchCV(
        LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        param_grid={"C": [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]},
        scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    )
    grid.fit(X, y)
    return float(grid.best_params_["C"])


def evaluate_calibration_methods(X: np.ndarray, y: np.ndarray, best_C: float) -> dict:
    """Returns Brier scores for raw / sigmoid / isotonic, all via honest
    nested-CV out-of-fold predictions (train set only).
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    raw_oof = cross_val_predict(
        LogisticRegression(C=best_C, random_state=RANDOM_STATE, max_iter=1000), X, y, cv=cv, method="predict_proba"
    )[:, 1]
    raw_brier = brier_score_loss(y, raw_oof)

    results = {"none": raw_brier}
    calibrated_oofs = {"none": raw_oof}
    for method in ["sigmoid", "isotonic"]:
        clf = CalibratedClassifierCV(
            LogisticRegression(C=best_C, random_state=RANDOM_STATE, max_iter=1000), method=method, cv=5
        )
        oof = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
        results[method] = brier_score_loss(y, oof)
        calibrated_oofs[method] = oof

    return {"brier_scores": results, "oof_predictions": calibrated_oofs}


def choose_calibration_method(brier_scores: dict, min_relative_improvement: float = 0.01) -> str:
    """Adopt calibration only if it beats the raw model's Brier score by
    at least `min_relative_improvement` (1% relative, i.e. not noise).
    """
    raw = brier_scores["none"]
    best_method, best_score = "none", raw
    for method in ["sigmoid", "isotonic"]:
        if brier_scores[method] < best_score:
            best_method, best_score = method, brier_scores[method]
    if best_method == "none":
        return "none"
    relative_improvement = (raw - best_score) / raw
    return best_method if relative_improvement >= min_relative_improvement else "none"


def build_final_meta_learner(X: np.ndarray, y: np.ndarray, best_C: float, calibration_method: str):
    base = LogisticRegression(C=best_C, random_state=RANDOM_STATE, max_iter=1000)
    if calibration_method == "none":
        base.fit(X, y)
        return base
    clf = CalibratedClassifierCV(base, method=calibration_method, cv=5)
    clf.fit(X, y)
    return clf
