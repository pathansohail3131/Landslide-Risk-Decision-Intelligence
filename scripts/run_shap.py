"""SHAP explainability for all 5 base models + the stacking meta-learner,
computed on the locked test set (never train — consistent with the
inherited project's approach, which was correct here).
"""
from __future__ import annotations

import pandas as pd

from src.config import get_path
from src.data.load import build_modeling_frame, get_train_test
from src.explainability.shap_analysis import (
    save_shap_outputs,
    shap_for_ann,
    shap_for_meta,
    shap_for_rf,
    shap_for_svm,
    shap_for_tree_native,
)
from src.ensemble.stacking import BASE_MODEL_KEYS
from src.models.loader import load_all_pipelines, load_meta_learner
from src.preprocessing.pipeline import FEATURE_COLS, get_category_levels


def main():
    model_df, _metadata_df, _qc = build_modeling_frame()
    train_df, test_df = get_train_test(model_df)
    category_levels = get_category_levels(model_df)
    pipelines = load_all_pipelines(category_levels)
    meta_model = load_meta_learner()

    out_dir = get_path("results_shap_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("SHAP: RandomForest (TreeExplainer, one-hot expanded features, full test set)...")
    sv, names = shap_for_rf(pipelines["rf"], test_df)
    save_shap_outputs("random_forest", sv, names, out_dir)

    print("SHAP: XGBoost (TreeExplainer, native categorical, full test set)...")
    sv, names = shap_for_tree_native(pipelines["xgb"].model_, test_df, category_levels)
    save_shap_outputs("xgboost", sv, names, out_dir)

    print("SHAP: CatBoost (TreeExplainer, native categorical, full test set)...")
    sv, names = shap_for_tree_native(pipelines["cb"].model_, test_df, category_levels)
    save_shap_outputs("catboost", sv, names, out_dir)

    print("SHAP: SVM (KernelExplainer, 150-row test subsample — full test set is too slow)...")
    sv, names, idx = shap_for_svm(pipelines["svm"], train_df, test_df)
    save_shap_outputs("svm", sv, names, out_dir)

    print("SHAP: ANN (GradientExplainer, 150-row test subsample)...")
    sv, names, idx = shap_for_ann(pipelines["ann"], train_df, test_df)
    save_shap_outputs("ann", sv, names, out_dir)

    print("SHAP: meta-learner (LinearExplainer/KernelExplainer on base-model probabilities)...")
    oof_dir = get_path("models_oof_dir")
    test_feat = None
    for key in BASE_MODEL_KEYS:
        f = pd.read_csv(oof_dir / f"{key}_test_pred.csv")
        test_feat = f if test_feat is None else test_feat.merge(f, on="row_id")
    meta_feature_cols = [f"{k}_test_pred" for k in BASE_MODEL_KEYS]
    X_meta_test = test_feat[meta_feature_cols].to_numpy()
    sv, names = shap_for_meta(meta_model, X_meta_test, BASE_MODEL_KEYS)
    save_shap_outputs("meta_learner", sv, names, out_dir)

    # cross-model comparison: normalize each model's mean|SHAP| to 0-1 and
    # average across models that share the same ORIGINAL 15 factor names
    # (tree-native models: xgboost/catboost; RF/SVM/ANN use expanded
    # one-hot names, so their per-category SHAP is grouped back to the
    # parent factor for comparability).
    def to_parent_factor(name: str) -> str:
        # strip the ColumnTransformer's "continuous__"/"categorical__" prefix
        stripped = name.split("__", 1)[1] if "__" in name else name
        for f in FEATURE_COLS:
            if stripped == f or stripped.startswith(f"{f}_"):
                return f
        return stripped

    tables = {}
    for model_name, cols in [("xgboost", FEATURE_COLS), ("catboost", FEATURE_COLS)]:
        df = pd.read_csv(out_dir / f"{model_name}_shap_importance.csv")
        tables[model_name] = df.set_index("feature")["mean_abs_shap"]
    for model_name in ["random_forest", "svm", "ann"]:
        df = pd.read_csv(out_dir / f"{model_name}_shap_importance.csv")
        df["parent"] = df["feature"].apply(to_parent_factor)
        grouped = df.groupby("parent")["mean_abs_shap"].sum()
        tables[model_name] = grouped

    comparison = pd.DataFrame(tables)
    comparison_norm = comparison / comparison.max()
    comparison_norm["mean_normalized_importance"] = comparison_norm.mean(axis=1)
    comparison_norm = comparison_norm.sort_values("mean_normalized_importance", ascending=False)
    comparison_norm.to_csv(out_dir / "full_5model_shap_comparison.csv")
    print("\nCross-model normalized SHAP importance (top factors):")
    print(comparison_norm.head(10))


if __name__ == "__main__":
    main()
