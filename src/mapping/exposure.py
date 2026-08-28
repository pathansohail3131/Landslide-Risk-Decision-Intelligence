"""Exposure and priority-risk mapping.

IMPORTANT LIMITATION (documented, not silently assumed away): the only
exposure layer available anywhere in this repository is an OSM-derived
roads shapefile (data/processed/roads_uk.shp). No settlements, buildings,
population grid, or critical-facility data exists in the project. Roads
are a legitimate, commonly-used exposure proxy in landslide risk studies
(transport-network disruption is a real consequence, and road density
often correlates with population/asset density), but the resulting
priority-risk map reflects "high susceptibility near roads," not
comprehensive population or asset exposure. This must be stated wherever
the priority-risk map is shown.

Method: a road-proximity exposure weight is computed as a distance-decay
function (not an arbitrary multiply of two unrelated normalized 0-1
scales, which the spec explicitly warns against) — pixels ON a road get
weight 1.0, decaying linearly to 0 at the furthest configured buffer
distance (config['exposure']['road_buffer_distances_m'], default 500m
outer band). Priority-risk = susceptibility * exposure_weight, i.e. a
location only becomes "priority" if it is BOTH susceptible AND close to
the one exposure asset this project has data for.
"""
from __future__ import annotations

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from scipy.ndimage import distance_transform_edt

from src.config import get_path, load_config
from src.spatial.raster_utils import GridSpec

cfg = load_config()


def compute_road_distance_raster(grid: GridSpec) -> np.ndarray:
    """Euclidean distance (metres) from every pixel to the nearest road
    segment, rasterized at the same grid as the conditioning factors.
    """
    roads = gpd.read_file(get_path("roads"))
    if str(roads.crs) != grid.crs:
        roads = roads.to_crs(grid.crs)

    road_mask = geometry_mask(
        roads.geometry, out_shape=grid.shape, transform=grid.transform, invert=True
    )
    # distance_transform_edt gives distance to nearest False pixel by default,
    # so invert: distance FROM every pixel TO the nearest True (road) pixel
    px_size = abs(grid.transform.a)
    dist_px = distance_transform_edt(~road_mask)
    return dist_px * px_size


def road_exposure_weight(distance_m: np.ndarray) -> np.ndarray:
    """Linear distance-decay: 1.0 on/at a road, 0.0 at or beyond the
    outermost configured buffer distance.
    """
    max_dist = max(cfg["exposure"]["road_buffer_distances_m"])
    weight = 1.0 - np.clip(distance_m / max_dist, 0, 1)
    return weight


def compute_priority_risk(susceptibility: np.ndarray, exposure_weight: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    priority = susceptibility * exposure_weight
    priority = np.where(valid_mask, priority, np.nan)
    return priority
