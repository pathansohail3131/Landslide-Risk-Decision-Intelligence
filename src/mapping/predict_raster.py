"""Windowed 30m raster prediction: applies the exact trained preprocessing
+ 5 base models + stacking meta-learner + consensus/uncertainty to every
pixel of the aligned raster stack, writing GeoTIFFs.

Processed row-block by row-block (config['mapping']['chunk_rows']) so
memory use is bounded regardless of the ~20.8M-pixel raster (5554x3738).
Nodata/invalid pixels (outside the raster's real data area, or nodata in
ANY of the 14 factor layers) are masked out in every output raster rather
than fed to the models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio

from src.config import load_config
from src.ensemble.stacking import BASE_MODEL_KEYS
from src.preprocessing.pipeline import FEATURE_COLS
from src.spatial.raster_utils import read_factor_stack
from src.uncertainty.consensus import binary_entropy

cfg = load_config()
NODATA = -9999.0


def _pixels_to_frame(raw_stack: dict[str, np.ndarray], row_slice: slice) -> pd.DataFrame:
    data = {feat: raw_stack[feat][row_slice, :].ravel() for feat in FEATURE_COLS}
    return pd.DataFrame(data)


def predict_full_stack(pipelines: dict, meta_model, rainfall_multiplier: float = 0.0, progress: bool = True):
    """Returns dict of 2D arrays: {'susceptibility', 'consensus_mean',
    'consensus_std', 'entropy', <model>_prob for each base model}, plus the
    GridSpec and valid_mask, all at the native raster resolution.

    rainfall_multiplier: fractional change applied to the rainfall layer
    before prediction (0.0 = baseline; 0.10 = +10% rainfall scenario).
    """
    raw_stack, grid, valid_mask = read_factor_stack()
    if rainfall_multiplier != 0.0:
        raw_stack = dict(raw_stack)
        raw_stack["rainfall"] = raw_stack["rainfall"] * (1.0 + rainfall_multiplier)

    height, width = grid.shape
    chunk_rows = cfg["mapping"]["chunk_rows"]

    out = {
        "susceptibility": np.full((height, width), np.nan, dtype="float32"),
        "consensus_mean": np.full((height, width), np.nan, dtype="float32"),
        "consensus_std": np.full((height, width), np.nan, dtype="float32"),
        "entropy": np.full((height, width), np.nan, dtype="float32"),
    }
    for key in BASE_MODEL_KEYS:
        out[f"{key}_prob"] = np.full((height, width), np.nan, dtype="float32")

    n_chunks = int(np.ceil(height / chunk_rows))
    for i in range(n_chunks):
        r0, r1 = i * chunk_rows, min((i + 1) * chunk_rows, height)
        row_slice = slice(r0, r1)
        chunk_valid = valid_mask[row_slice, :].ravel()
        if not chunk_valid.any():
            continue

        X_chunk = _pixels_to_frame(raw_stack, row_slice)
        X_valid = X_chunk.loc[chunk_valid].reset_index(drop=True)

        base_probs = {}
        for key in BASE_MODEL_KEYS:
            base_probs[key] = pipelines[key].predict_proba(X_valid)

        meta_X = np.column_stack([base_probs[k] for k in BASE_MODEL_KEYS])
        susceptibility = meta_model.predict_proba(meta_X)[:, 1]

        stacked = np.column_stack([base_probs[k] for k in BASE_MODEL_KEYS])
        mean_p = stacked.mean(axis=1)
        std_p = stacked.std(axis=1)
        ent = binary_entropy(mean_p)

        shape_2d = (r1 - r0, width)
        flat_valid_idx = np.where(chunk_valid)[0]

        def scatter(dest_2d, values):
            flat = dest_2d[row_slice, :].ravel()
            flat[flat_valid_idx] = values
            dest_2d[row_slice, :] = flat.reshape(shape_2d)

        scatter(out["susceptibility"], susceptibility)
        scatter(out["consensus_mean"], mean_p)
        scatter(out["consensus_std"], std_p)
        scatter(out["entropy"], ent)
        for key in BASE_MODEL_KEYS:
            scatter(out[f"{key}_prob"], base_probs[key])

        if progress:
            print(f"  chunk {i+1}/{n_chunks} rows [{r0}:{r1}) — {chunk_valid.sum()} valid px")

    return out, grid, valid_mask


def write_raster(array: np.ndarray, grid, out_path, nodata=NODATA, dtype="float32"):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.where(np.isnan(array), nodata, array).astype(dtype)
    with rasterio.open(
        out_path, "w",
        driver="GTiff",
        height=grid.height, width=grid.width,
        count=1, dtype=dtype,
        crs=grid.crs, transform=grid.transform,
        nodata=nodata, compress="lzw",
    ) as dst:
        dst.write(arr, 1)
