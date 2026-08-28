"""Generate the 30m susceptibility, consensus/uncertainty, and priority-risk
GeoTIFFs from the trained models. This is the stage the inherited project
never completed (day-12.ipynb failed on a missing feature_stack.tif).
"""
from __future__ import annotations

import numpy as np

from src.config import get_path
from src.data.load import build_modeling_frame
from src.ensemble.stacking import BASE_MODEL_KEYS, load_oof_features
from src.mapping.exposure import compute_priority_risk, compute_road_distance_raster, road_exposure_weight
from src.mapping.predict_raster import predict_full_stack, write_raster
from src.models.loader import load_all_pipelines, load_meta_learner
from src.preprocessing.pipeline import get_category_levels
from src.uncertainty.consensus import classify_consensus, compute_consensus
import pandas as pd


def _training_disagreement_threshold() -> float:
    """Median across-model std, computed on the TRAINING set's stratified-CV
    OOF predictions — fixed once so "high disagreement" means the same thing
    across the baseline map and every rainfall scenario map, rather than
    being redefined by whatever pixel population happens to be in each run.
    """
    oof = load_oof_features("stratified")
    cols = [f"{k}_oof_pred_stratified" for k in BASE_MODEL_KEYS]
    stats = compute_consensus(oof[cols].rename(columns=dict(zip(cols, BASE_MODEL_KEYS))))
    return float(stats["std_prob"].median())


def main():
    model_df, _metadata_df, _qc = build_modeling_frame()
    category_levels = get_category_levels(model_df)
    pipelines = load_all_pipelines(category_levels)
    meta_model = load_meta_learner()
    disagreement_threshold = _training_disagreement_threshold()
    print(f"Disagreement threshold (median training-OOF std, fixed for all maps): {disagreement_threshold:.4f}")

    print("Running baseline (no rainfall modification) full-raster prediction...")
    out, grid, valid_mask = predict_full_stack(pipelines, meta_model, rainfall_multiplier=0.0)

    maps_dir = get_path("outputs_maps_dir")
    gis_dir = get_path("gis_output_dir") / "risk_raster"

    write_raster(out["susceptibility"], grid, maps_dir / "susceptibility_probability.tif")
    write_raster(out["susceptibility"], grid, gis_dir / "susceptibility_probability.tif")
    write_raster(out["consensus_mean"], grid, maps_dir / "consensus_mean.tif")
    write_raster(out["consensus_std"], grid, maps_dir / "uncertainty_disagreement.tif")
    write_raster(out["entropy"], grid, maps_dir / "uncertainty_entropy.tif")
    for key in ["rf", "xgb", "cb", "svm", "ann"]:
        write_raster(out[f"{key}_prob"], grid, maps_dir / f"{key}_probability.tif")

    # ---- consensus classification raster (categorical, encoded as ints for GeoTIFF) ----
    valid_flat = valid_mask.ravel()
    consensus_input = pd.DataFrame({
        "rf": out["rf_prob"].ravel()[valid_flat], "xgb": out["xgb_prob"].ravel()[valid_flat],
        "cb": out["cb_prob"].ravel()[valid_flat], "svm": out["svm_prob"].ravel()[valid_flat],
        "ann": out["ann_prob"].ravel()[valid_flat],
    })
    consensus_stats = compute_consensus(consensus_input)
    labels = classify_consensus(consensus_stats, susceptibility_threshold=0.5, disagreement_threshold=disagreement_threshold)
    label_codes = {"high_confidence_low_risk": 1, "uncertain_low_risk": 2,
                   "uncertain_high_risk": 3, "high_confidence_high_risk": 4}
    code_arr = np.full(valid_mask.shape, -9999, dtype="int16")
    code_flat = code_arr.ravel()
    code_flat[valid_flat] = labels.map(label_codes).to_numpy()
    code_arr = code_flat.reshape(valid_mask.shape)
    write_raster(code_arr.astype("float32"), grid, maps_dir / "consensus_classification.tif", nodata=-9999.0, dtype="float32")

    # ---- exposure + priority risk ----
    print("Computing road-distance exposure layer...")
    road_dist = compute_road_distance_raster(grid)
    exposure_weight = road_exposure_weight(road_dist)
    priority_risk = compute_priority_risk(out["susceptibility"], exposure_weight, valid_mask)
    write_raster(exposure_weight, grid, maps_dir / "exposure_weight_roads.tif")
    write_raster(priority_risk, grid, maps_dir / "priority_risk.tif")
    write_raster(priority_risk, grid, gis_dir / "priority_risk.tif")

    print(f"\nSaved susceptibility/consensus/uncertainty/exposure/priority-risk rasters to {maps_dir}")

    # quick summary stats for sanity-checking
    valid_vals = out["susceptibility"][valid_mask]
    print(f"Susceptibility: min={valid_vals.min():.3f} mean={valid_vals.mean():.3f} max={valid_vals.max():.3f}")
    print(f"Valid pixels: {valid_mask.sum():,} / {valid_mask.size:,} ({100*valid_mask.mean():.1f}%)")


if __name__ == "__main__":
    main()
