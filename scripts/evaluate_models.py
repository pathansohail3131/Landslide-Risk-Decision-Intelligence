"""Consolidated evaluation figures: ROC curves, PR curves, calibration
curve, and confusion matrix for the stacked ensemble on the locked test
set, plus a stratified-vs-spatial CV bar comparison for every base model.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix

from src.config import get_path
from src.data.load import build_modeling_frame, get_train_test
from src.ensemble.stacking import BASE_MODEL_KEYS, load_test_features


def main():
    model_df, _metadata_df, _qc = build_modeling_frame()
    _train_df, test_df = get_train_test(model_df)

    fig_dir = get_path("outputs_figures_dir")
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = get_path("outputs_metrics_dir")

    test_feat = load_test_features().merge(model_df[["row_id", "label"]], on="row_id")
    meta = pd.read_csv(get_path("models_meta_dir") / "meta_test_predictions.csv")
    y_test = meta["label"].to_numpy()
    meta_prob = meta["meta_prob"].to_numpy()

    # ---- ROC curves: 5 base models + stacked ensemble ----
    fig, ax = plt.subplots(figsize=(7, 7))
    for key in BASE_MODEL_KEYS:
        RocCurveDisplay.from_predictions(test_feat["label"], test_feat[f"{key}_test_pred"], name=key, ax=ax)
    RocCurveDisplay.from_predictions(y_test, meta_prob, name="stacked_ensemble", ax=ax, linewidth=2.5)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_title("ROC — locked test set")
    fig.savefig(fig_dir / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- PR curves ----
    fig, ax = plt.subplots(figsize=(7, 7))
    for key in BASE_MODEL_KEYS:
        PrecisionRecallDisplay.from_predictions(test_feat["label"], test_feat[f"{key}_test_pred"], name=key, ax=ax)
    PrecisionRecallDisplay.from_predictions(y_test, meta_prob, name="stacked_ensemble", ax=ax, linewidth=2.5)
    ax.set_title("Precision-Recall — locked test set")
    fig.savefig(fig_dir / "pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- calibration curve ----
    fig, ax = plt.subplots(figsize=(7, 7))
    frac_pos, mean_pred = calibration_curve(y_test, meta_prob, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac_pos, marker="o", label="stacked_ensemble")
    ax.plot([0, 1], [0, 1], "k--", label="perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed positive fraction")
    ax.set_title("Calibration curve — locked test set")
    ax.legend()
    fig.savefig(fig_dir / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- confusion matrix (optimal threshold) ----
    with open(metrics_dir / "stacked_ensemble_metrics.json") as f:
        stacked_metrics = json.load(f)
    opt_thresh = stacked_metrics["optimal_threshold_value"]
    y_pred = (meta_prob >= opt_thresh).astype(int)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay(cm, display_labels=["no landslide", "landslide"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion matrix (threshold={opt_thresh:.3f})")
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- stratified vs spatial CV comparison bar chart ----
    cv_df = pd.read_csv(metrics_dir / "stratified_vs_spatial_cv.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(cv_df))
    width = 0.35
    ax.bar(x - width / 2, cv_df["stratified_mean_fold_auc"], width, yerr=cv_df["stratified_std_fold_auc"],
           label="Stratified CV", capsize=4)
    ax.bar(x + width / 2, cv_df["spatial_mean_fold_auc"], width, yerr=cv_df["spatial_std_fold_auc"],
           label="Spatial block CV", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels(cv_df["model"])
    ax.set_ylabel("Mean fold AUC")
    ax.set_title("Stratified vs. spatial cross-validation — generalization gap")
    ax.legend()
    fig.savefig(fig_dir / "stratified_vs_spatial_cv.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved evaluation figures to {fig_dir}")


if __name__ == "__main__":
    main()
