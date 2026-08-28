"""Raster alignment checks + the feature-stack builder.

The inherited project never built data/processed/feature_stack.tif (the
one attempt, notebooks/day-12.ipynb, fails with a file-not-found error).
This module builds it directly from the 14 already-aligned per-factor
rasters (config['paths']['factor_rasters']) instead of assuming a
pre-built stack exists.

Alignment is verified, never silently resampled: all 14 rasters must
already share identical CRS/transform/shape (they do — 24 of 27 processed
rasters share the common 5554x3738 / 30.463m / EPSG:32643 grid; see the
Phase 0 audit). If any raster doesn't match, this raises rather than
reprojecting on the fly, per the "do not silently resample" instruction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.transform import Affine

from src.config import get_path, load_config
from src.preprocessing.pipeline import FEATURE_COLS

cfg = load_config()


@dataclass
class GridSpec:
    crs: str
    transform: Affine
    width: int
    height: int
    nodata: float | None = -9999.0

    @property
    def shape(self):
        return (self.height, self.width)


def get_reference_grid() -> GridSpec:
    """Uses the elevation raster (dem_filled.tif) as the reference grid —
    it's part of the common aligned set.
    """
    path = get_path("factor_rasters", "elevation")
    with rasterio.open(path) as src:
        return GridSpec(crs=str(src.crs), transform=src.transform, width=src.width, height=src.height)


def verify_raster_alignment() -> dict:
    """Checks every factor raster (elevation, slope, aspect, ... rainfall)
    against the reference grid. Returns a report; raises AssertionError on
    any mismatch so misaligned data is never silently used.
    """
    ref = get_reference_grid()
    report = {}
    for factor in cfg["paths"]["factor_rasters"]:
        path = get_path("factor_rasters", factor)
        with rasterio.open(path) as src:
            ok_crs = str(src.crs) == ref.crs
            ok_shape = (src.height, src.width) == (ref.height, ref.width)
            ok_transform = src.transform.almost_equals(ref.transform, precision=1e-3)
            report[factor] = {
                "path": str(path),
                "crs": str(src.crs),
                "shape": (src.height, src.width),
                "matches_reference": bool(ok_crs and ok_shape and ok_transform),
                "nodata": src.nodata,
            }
    mismatched = {k: v for k, v in report.items() if not v["matches_reference"]}
    if mismatched:
        raise AssertionError(f"Raster alignment mismatch, refusing to silently resample: {mismatched}")
    return report


def read_factor_stack(mask_path=None) -> tuple[dict[str, np.ndarray], GridSpec, np.ndarray]:
    """Reads all 14 raw conditioning-factor rasters + derives aspect_sin/
    aspect_cos, returning {feature_name: 2D array} in the SAME feature
    space as FEATURE_COLS (minus categorical-vs-continuous distinctions —
    that's handled later by the same preprocessing pipeline used in
    training). Also returns a boolean valid-data mask (True = usable pixel:
    inside the raster's real data area for every layer, i.e. not nodata
    anywhere in the stack).
    """
    verify_raster_alignment()
    ref = get_reference_grid()

    raw = {}
    valid_mask = np.ones(ref.shape, dtype=bool)
    for factor, rel_path in cfg["paths"]["factor_rasters"].items():
        path = get_path("factor_rasters", factor)
        with rasterio.open(path) as src:
            arr = src.read(1).astype("float64")
            nodata = src.nodata
            if nodata is not None:
                valid_mask &= arr != nodata
            valid_mask &= np.isfinite(arr)
            raw[factor] = arr

    aspect_rad = np.deg2rad(raw.pop("aspect"))
    raw["aspect_sin"] = np.sin(aspect_rad)
    raw["aspect_cos"] = np.cos(aspect_rad)

    if cfg["data"]["spi_log_transform"]:
        spi = raw.pop("SPI")
        safe_spi = np.where(spi > 0, spi, np.nan)
        valid_mask &= np.isfinite(safe_spi)
        raw["SPI_log"] = np.log1p(np.clip(safe_spi, 0, None))

    missing = set(FEATURE_COLS) - set(raw.keys())
    if missing:
        raise ValueError(f"Feature stack missing columns required by the trained models: {missing}")

    return raw, ref, valid_mask
