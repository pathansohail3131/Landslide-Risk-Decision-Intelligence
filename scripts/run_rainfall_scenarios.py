"""Rainfall what-if scenarios.

These are experimental, model-based sensitivity experiments, NOT climate
projections: the rainfall conditioning-factor layer (5-year CHIRPS mean)
is scaled by a fixed percentage, every other conditioning factor is held
constant, and the trained stacking ensemble is re-run over the full
raster. This isolates the model's learned sensitivity to rainfall alone —
it says nothing about how likely a given rainfall increase actually is,
or how other factors (e.g. saturated soil feedbacks) might co-vary with
heavier rainfall in reality.
"""
from __future__ import annotations

import shutil

import numpy as np
import rasterio

from src.config import get_path, load_config
from src.data.load import build_modeling_frame
from src.mapping.predict_raster import predict_full_stack, write_raster
from src.models.loader import load_all_pipelines, load_meta_learner
from src.preprocessing.pipeline import get_category_levels

cfg = load_config()


def _load_existing_baseline():
    """Reuse the baseline susceptibility raster already produced by
    scripts.generate_maps instead of re-running the full-raster prediction
    a second time (same rainfall_multiplier=0.0 result, expensive to redo).
    """
    path = get_path("outputs_maps_dir") / "susceptibility_probability.tif"
    if not path.exists():
        return None
    with rasterio.open(path) as src:
        arr = src.read(1)
        nodata = src.nodata
        arr = np.where(arr == nodata, np.nan, arr) if nodata is not None else arr
        valid_mask = ~np.isnan(arr)
    return arr, valid_mask


def main():
    model_df, _metadata_df, _qc = build_modeling_frame()
    category_levels = get_category_levels(model_df)
    pipelines = load_all_pipelines(category_levels)
    meta_model = load_meta_learner()

    scenarios = cfg["rainfall_scenarios"]["scenarios"]
    maps_dir = get_path("outputs_maps_dir") / "rainfall_scenarios"
    maps_dir.mkdir(parents=True, exist_ok=True)

    existing_baseline = _load_existing_baseline()
    baseline_susc, baseline_valid_mask = (existing_baseline if existing_baseline else (None, None))
    if existing_baseline is not None:
        print("Reusing baseline susceptibility raster from scripts.generate_maps (rainfall x1.00)...")
        shutil.copy(get_path("outputs_maps_dir") / "susceptibility_probability.tif", maps_dir / "susceptibility_baseline.tif")

    for name, pct in scenarios.items():
        if name == "baseline" and baseline_susc is not None:
            valid_vals = baseline_susc[baseline_valid_mask]
            print("\n=== Scenario: baseline (reused) ===")
            print(f"  susceptibility: mean={valid_vals.mean():.4f} "
                  f"pct_high(>=0.6)={100*(valid_vals >= 0.6).mean():.2f}%")
            continue

        print(f"\n=== Scenario: {name} (rainfall x{1+pct:.2f}) ===")
        out, grid, valid_mask = predict_full_stack(pipelines, meta_model, rainfall_multiplier=pct, progress=False)
        write_raster(out["susceptibility"], grid, maps_dir / f"susceptibility_{name}.tif")

        if name == "baseline":
            baseline_susc, baseline_valid_mask = out["susceptibility"].copy(), valid_mask
        else:
            ref_baseline = baseline_susc if baseline_susc is not None else out["susceptibility"]
            delta = out["susceptibility"] - ref_baseline
            write_raster(delta, grid, maps_dir / f"delta_{name}_vs_baseline.tif")
            valid_delta = delta[valid_mask]
            print(f"  delta susceptibility vs baseline: mean={np.nanmean(valid_delta):+.4f} "
                  f"p95={np.nanpercentile(valid_delta, 95):+.4f} max={np.nanmax(valid_delta):+.4f}")

        valid_vals = out["susceptibility"][valid_mask]
        print(f"  susceptibility: mean={valid_vals.mean():.4f} "
              f"pct_high(>=0.6)={100*(valid_vals >= 0.6).mean():.2f}%")

    print(f"\nSaved rainfall scenario rasters to {maps_dir}")


if __name__ == "__main__":
    main()
