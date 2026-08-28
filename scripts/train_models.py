"""Train all 5 base models.

For each model:
  1. Run 5-fold STRATIFIED CV (label-stratified only) -> OOF predictions + fold AUCs.
  2. Run 5-fold SPATIAL BLOCK CV (src/validation/spatial_cv.py) -> OOF predictions + fold AUCs.
     Same model/preprocessing/SMOTE-ENN code path as (1) — only the fold
     assignment differs — so any AUC gap between the two is attributable to
     spatial autocorrelation/leakage, not implementation differences.
  3. Fit a FINAL model on the full training set (SMOTE-ENN applied once to
     the whole training set) and evaluate ONCE on the locked test set.

The stratified-CV OOF predictions (step 1) are what feed the stacking
meta-learner later (models/oof/), matching the inherited project's
architecture. The spatial-CV OOF predictions are saved separately, purely
as a generalization diagnostic (outputs/metrics/), and are not used for
stacking — mixing two different fold assignments into one meta-learner
input would make the meta-learner's own OOF discipline incoherent.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import get_path, load_config
from src.data.load import build_modeling_frame, get_train_test
from src.evaluation.metrics import full_metrics
from src.models.ann_model import ANNPipeline
from src.models.base import run_cv, save_json
from src.models.catboost_model import CatBoostPipeline
from src.models.random_forest import RandomForestPipeline
from src.models.svm_model import SVMPipeline
from src.models.xgboost_model import XGBoostPipeline
from src.preprocessing.pipeline import FEATURE_COLS, get_category_levels
from src.validation.spatial_cv import SpatialBlockKFold

cfg = load_config()
RANDOM_STATE = cfg["project"]["random_state"]


def build_factories(category_levels):
    return {
        "rf": lambda: RandomForestPipeline(),
        "xgb": lambda: XGBoostPipeline(category_levels=category_levels),
        "cb": lambda: CatBoostPipeline(category_levels=category_levels),
        "svm": lambda: SVMPipeline(),
        "ann": lambda: ANNPipeline(),
    }


def main():
    t0 = time.time()
    model_df, metadata_df, qc_report = build_modeling_frame()
    print("QC report:", qc_report)
    train_df, test_df = get_train_test(model_df)
    print(f"train={train_df.shape} test={test_df.shape}")

    category_levels = get_category_levels(model_df)
    print("Category levels (fixed globally):", category_levels)

    coords = metadata_df.set_index("row_id")[["X", "Y"]]
    train_coords = coords.loc[train_df["row_id"]].to_numpy()

    strat_cv = StratifiedKFold(n_splits=cfg["cv"]["stratified"]["n_splits"], shuffle=True, random_state=RANDOM_STATE)
    spatial_cv = SpatialBlockKFold(
        n_splits=cfg["cv"]["spatial"]["n_splits"],
        n_blocks=cfg["cv"]["spatial"]["n_blocks"],
        random_state=RANDOM_STATE,
    )

    factories = build_factories(category_levels)
    y_train = train_df["label"].to_numpy()
    y_test = test_df["label"].to_numpy()

    oof_dir = get_path("models_oof_dir")
    base_dir = get_path("models_base_dir")
    metrics_dir = get_path("outputs_metrics_dir")
    oof_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    cv_comparison_rows = []

    for key, factory in factories.items():
        print(f"\n=== {key} ===")

        t1 = time.time()
        strat_oof, strat_fold_metrics = run_cv(factory, train_df, strat_cv)
        print(f"  stratified CV done in {time.time()-t1:.1f}s, OOF AUC="
              f"{full_metrics(y_train, strat_oof)['roc_auc']:.4f}")

        t1 = time.time()
        spatial_oof, spatial_fold_metrics = run_cv(factory, train_df, spatial_cv, groups=train_coords)
        print(f"  spatial CV done in {time.time()-t1:.1f}s, OOF AUC="
              f"{full_metrics(y_train, spatial_oof)['roc_auc']:.4f}")

        # final model: fit once on the FULL training set, evaluate once on the LOCKED test set
        t1 = time.time()
        final_pipe = factory()
        final_pipe.fit(train_df[FEATURE_COLS], y_train)
        test_probs = final_pipe.predict_proba(test_df[FEATURE_COLS])
        print(f"  final fit + test predict done in {time.time()-t1:.1f}s")

        model_dir = base_dir / ("random_forest" if key == "rf" else "xgboost" if key == "xgb"
                                 else "catboost" if key == "cb" else "svm" if key == "svm" else "ann")
        final_pipe.save(model_dir)

        pd.DataFrame({"row_id": train_df["row_id"], f"{key}_oof_pred_stratified": strat_oof}).to_csv(
            oof_dir / f"{key}_oof_train_stratified.csv", index=False
        )
        pd.DataFrame({"row_id": train_df["row_id"], f"{key}_oof_pred_spatial": spatial_oof}).to_csv(
            oof_dir / f"{key}_oof_train_spatial.csv", index=False
        )
        pd.DataFrame({"row_id": test_df["row_id"], f"{key}_test_pred": test_probs}).to_csv(
            oof_dir / f"{key}_test_pred.csv", index=False
        )

        strat_metrics = full_metrics(y_train, strat_oof)
        spatial_metrics = full_metrics(y_train, spatial_oof)
        test_metrics = full_metrics(y_test, test_probs)

        save_json(
            {
                "model": key,
                "stratified_cv": {"oof_metrics": strat_metrics, "fold_metrics": strat_fold_metrics},
                "spatial_cv": {"oof_metrics": spatial_metrics, "fold_metrics": spatial_fold_metrics},
                "test_metrics": test_metrics,
            },
            metrics_dir / f"{key}_metrics.json",
        )

        summary_rows.append({
            "model": key,
            "stratified_oof_auc": strat_metrics["roc_auc"],
            "spatial_oof_auc": spatial_metrics["roc_auc"],
            "auc_gap_strat_minus_spatial": strat_metrics["roc_auc"] - spatial_metrics["roc_auc"],
            "test_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_f1": test_metrics["f1"],
            "test_recall": test_metrics["recall"],
            "test_precision": test_metrics["precision"],
            "test_mcc": test_metrics["mcc"],
            "test_brier": test_metrics["brier_score"],
        })
        cv_comparison_rows.append({
            "model": key,
            "stratified_mean_fold_auc": float(np.nanmean([m["val_auc"] for m in strat_fold_metrics])),
            "stratified_std_fold_auc": float(np.nanstd([m["val_auc"] for m in strat_fold_metrics])),
            "spatial_mean_fold_auc": float(np.nanmean([m["val_auc"] for m in spatial_fold_metrics])),
            "spatial_std_fold_auc": float(np.nanstd([m["val_auc"] for m in spatial_fold_metrics])),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(metrics_dir / "all_models_comparison.csv", index=False)
    print("\n", summary_df.to_string(index=False))

    cv_df = pd.DataFrame(cv_comparison_rows)
    cv_df.to_csv(metrics_dir / "stratified_vs_spatial_cv.csv", index=False)
    print("\n", cv_df.to_string(index=False))

    print(f"\nTotal training time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
