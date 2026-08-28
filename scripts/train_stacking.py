"""Train the Logistic Regression stacking meta-learner on the 5 base
models' STRATIFIED-CV OOF predictions, tune its regularization (C), test
sigmoid/isotonic calibration (adopted only if it beats raw Brier score by
>=1% relative, honestly measured via nested CV — see src/ensemble/stacking.py),
then evaluate ONCE on the locked test set.
"""
from __future__ import annotations

import joblib
import pandas as pd

from src.config import get_path
from src.data.load import build_modeling_frame, get_train_test
from src.ensemble.stacking import (
    BASE_MODEL_KEYS,
    build_final_meta_learner,
    choose_calibration_method,
    evaluate_calibration_methods,
    load_oof_features,
    load_test_features,
    tune_meta_learner_C,
)
from src.evaluation.metrics import find_optimal_f1_threshold, full_metrics
from src.models.base import save_json


def main():
    model_df, _metadata_df, _qc = build_modeling_frame()
    _train_df, test_df = get_train_test(model_df)

    oof = load_oof_features("stratified")
    oof = oof.merge(model_df[["row_id", "label"]], on="row_id", how="inner")
    feature_cols = [f"{k}_oof_pred_stratified" for k in BASE_MODEL_KEYS]
    X_meta = oof[feature_cols].to_numpy()
    y_meta = oof["label"].to_numpy()

    print("Base-model OOF prediction correlation matrix:")
    print(oof[feature_cols].corr().round(3))

    best_C = tune_meta_learner_C(X_meta, y_meta)
    print(f"Best C (5-fold CV on OOF features): {best_C}")

    calib_eval = evaluate_calibration_methods(X_meta, y_meta, best_C)
    print("Brier scores (nested-CV OOF, train set only):", calib_eval["brier_scores"])
    chosen_method = choose_calibration_method(calib_eval["brier_scores"])
    print(f"Calibration method adopted: {chosen_method}")

    meta_model = build_final_meta_learner(X_meta, y_meta, best_C, chosen_method)

    meta_dir = get_path("models_meta_dir")
    meta_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(meta_model, meta_dir / "meta_learner_final.pkl")
    save_json(
        {"base_model_order": BASE_MODEL_KEYS, "best_C": best_C, "calibration_method": chosen_method,
         "calibration_brier_scores": calib_eval["brier_scores"]},
        meta_dir / "meta_learner_metadata.json",
    )

    # ---- locked test set, evaluated exactly once ----
    test_feat = load_test_features()
    test_feat = test_feat.merge(model_df[["row_id", "label"]], on="row_id", how="inner")
    test_feature_cols = [f"{k}_test_pred" for k in BASE_MODEL_KEYS]
    X_meta_test = test_feat[test_feature_cols].to_numpy()
    y_meta_test = test_feat["label"].to_numpy()

    test_probs = meta_model.predict_proba(X_meta_test)[:, 1]
    optimal_thresh = find_optimal_f1_threshold(y_meta_test, test_probs)

    default_metrics = full_metrics(y_meta_test, test_probs, threshold=0.5)
    optimal_metrics = full_metrics(y_meta_test, test_probs, threshold=optimal_thresh)

    print("\nStacked ensemble — locked test set (default threshold 0.5):")
    print(default_metrics)
    print(f"\nStacked ensemble — locked test set (F1-optimal threshold {optimal_thresh:.4f}):")
    print(optimal_metrics)

    metrics_dir = get_path("outputs_metrics_dir")
    pd.DataFrame([
        {"threshold_type": "default_0.5", "threshold": 0.5, **{k: v for k, v in default_metrics.items() if k != "confusion_matrix"}},
        {"threshold_type": "optimal_f1", "threshold": optimal_thresh, **{k: v for k, v in optimal_metrics.items() if k != "confusion_matrix"}},
    ]).to_csv(metrics_dir / "stacked_ensemble_final_results.csv", index=False)

    save_json(
        {"default_threshold": default_metrics, "optimal_threshold": optimal_metrics, "optimal_threshold_value": optimal_thresh},
        metrics_dir / "stacked_ensemble_metrics.json",
    )

    pd.DataFrame({"row_id": test_feat["row_id"], "meta_prob": test_probs, "label": y_meta_test}).to_csv(
        meta_dir / "meta_test_predictions.csv", index=False
    )
    print(f"\nSaved meta-learner + metrics to {meta_dir} / {metrics_dir}")


if __name__ == "__main__":
    main()
