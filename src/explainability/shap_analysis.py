"""SHAP explainability across all 5 base models + the meta-learner.

Explainer choice per model family (same rationale as the inherited
project, which had this part right):
  - RandomForest, XGBoost, CatBoost: shap.TreeExplainer (exact, fast,
    tree-structure-aware).
  - SVM: shap.KernelExplainer (model-agnostic; SVM has no tree/gradient
    structure SHAP can exploit) — computed on a k-means background summary
    of the training set and a random TEST subsample, since KernelExplainer
    is O(n_background * n_explained) and the full test set is too slow.
  - ANN: shap.GradientExplainer (uses the network's gradients; much faster
    than KernelExplainer for a differentiable model) on a background
    sample of train and a random TEST subsample.
  - Meta-learner (Logistic Regression / CalibratedClassifierCV wrapping
    it): shap.LinearExplainer where possible (exact for a linear model);
    falls back to KernelExplainer if the model is a CalibratedClassifierCV
    (not a bare linear model SHAP can introspect).

RF and SVM/ANN operate in one-hot-expanded feature space (their
preprocessor turns LULC/lithology into multiple binary columns) — SHAP
values are reported per expanded column, which is MORE interpretable than
the inherited project's ordinal-coded RF SHAP, not less: "LULC=50 pushes
risk up" is a real statement; "LULC pushes risk up" (as an ordinal
integer) was not.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from src.preprocessing.pipeline import FEATURE_COLS, cast_native_categorical


def _expanded_feature_names(preprocessor) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def shap_for_tree_native(model, X_raw: pd.DataFrame, category_levels: dict) -> tuple[np.ndarray, list[str]]:
    """RF is NOT native-categorical (goes through _expanded path below);
    this is for XGBoost/CatBoost, which take the original 15 feature
    columns with LULC/lithology as `category` dtype.
    """
    Xc = cast_native_categorical(X_raw[FEATURE_COLS], category_levels)
    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    sv = explainer.shap_values(Xc)
    if isinstance(sv, list):  # some sklearn-API wrappers return [class0, class1]
        sv = sv[1]
    if sv.ndim == 3:  # (n, features, n_classes)
        sv = sv[:, :, 1]
    return sv, FEATURE_COLS


def shap_for_rf(rf_pipeline, X_raw: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    Xt = rf_pipeline.preprocessor_.transform(X_raw[FEATURE_COLS])
    names = _expanded_feature_names(rf_pipeline.preprocessor_)
    explainer = shap.TreeExplainer(rf_pipeline.model_, feature_perturbation="tree_path_dependent")
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, names


def shap_for_svm(svm_pipeline, X_train_raw: pd.DataFrame, X_explain_raw: pd.DataFrame, n_background=30, n_explain=150, seed=42):
    Xt_train = svm_pipeline.preprocessor_.transform(X_train_raw[FEATURE_COLS])
    names = _expanded_feature_names(svm_pipeline.preprocessor_)
    background = shap.kmeans(Xt_train, n_background)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_explain_raw), size=min(n_explain, len(X_explain_raw)), replace=False)
    X_sample_raw = X_explain_raw.iloc[idx]
    Xt_explain = svm_pipeline.preprocessor_.transform(X_sample_raw[FEATURE_COLS])

    explainer = shap.KernelExplainer(svm_pipeline.model_.predict_proba, background)
    sv = explainer.shap_values(Xt_explain, nsamples=100)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, names, idx


def shap_for_ann(ann_pipeline, X_train_raw: pd.DataFrame, X_explain_raw: pd.DataFrame, n_background=100, n_explain=150, seed=42):
    Xt_train = ann_pipeline.preprocessor_.transform(X_train_raw[FEATURE_COLS])
    names = _expanded_feature_names(ann_pipeline.preprocessor_)

    rng = np.random.default_rng(seed)
    bg_idx = rng.choice(len(Xt_train), size=min(n_background, len(Xt_train)), replace=False)
    background = Xt_train[bg_idx]

    idx = rng.choice(len(X_explain_raw), size=min(n_explain, len(X_explain_raw)), replace=False)
    X_sample_raw = X_explain_raw.iloc[idx]
    Xt_explain = ann_pipeline.preprocessor_.transform(X_sample_raw[FEATURE_COLS])

    explainer = shap.GradientExplainer(ann_pipeline.model_, background)
    sv = explainer.shap_values(Xt_explain)
    if isinstance(sv, list):
        sv = sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 0]
    return sv, names, idx


def shap_for_meta(meta_model, X_meta: np.ndarray, feature_names: list[str]):
    """meta_model may be a bare LogisticRegression (calibration not
    adopted) or a CalibratedClassifierCV wrapping one (calibration
    adopted) — LinearExplainer only introspects the former, so the latter
    falls back to KernelExplainer, which returns a 3D
    (n_samples, n_features, n_outputs) array for a 2-output predict_proba.
    """
    try:
        explainer = shap.LinearExplainer(meta_model, X_meta)
        sv = explainer.shap_values(X_meta)
    except Exception:
        background = shap.kmeans(X_meta, min(30, len(X_meta)))
        explainer = shap.KernelExplainer(meta_model.predict_proba, background)
        sv = explainer.shap_values(X_meta, nsamples=100)
    if isinstance(sv, list):
        sv = sv[1]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    return sv, feature_names


def importance_table(shap_values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    mean_abs = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def save_shap_outputs(name: str, shap_values: np.ndarray, feature_names: list[str], out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{name}_shap_values.npy", shap_values)
    importance_table(shap_values, feature_names).to_csv(out_dir / f"{name}_shap_importance.csv", index=False)
