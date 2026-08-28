"""Quantify spatial leakage risk between the locked train/test split.

The inherited pipeline splits with sklearn's plain stratified
train_test_split on label only (see notebooks/pre-processing2.py) — no
coordinate-based blocking. Because landslide susceptibility conditioning
factors (elevation, slope, NDVI, rainfall, ...) are spatially
autocorrelated, two points a few tens of metres apart are nearly
identical in feature space. If such near-duplicate points land on
opposite sides of the train/test boundary, test performance is inflated
by memorization of local terrain rather than genuine generalization.

This script measures, for every test point, the distance to its nearest
TRAIN point of the SAME class, and compares that to the distance
distribution to the nearest point of the same class within the training
set itself (a same-set baseline). If train->test nearest-neighbour
distances are systematically similar to (or smaller than) the
within-train baseline, the test set is not spatially independent of
training and reported metrics are likely optimistic.
"""
from __future__ import annotations

import json

import numpy as np
from scipy.spatial import cKDTree

from src.config import get_path
from src.data.load import build_modeling_frame, get_train_test


def run() -> dict:
    model_df, metadata_df, _qc = build_modeling_frame()
    train_df, test_df = get_train_test(model_df)

    coords = metadata_df.set_index("row_id")[["X", "Y"]]
    train_xy = coords.loc[train_df["row_id"]].to_numpy()
    test_xy = coords.loc[test_df["row_id"]].to_numpy()
    train_label = train_df["label"].to_numpy()
    test_label = test_df["label"].to_numpy()

    results = {}
    for cls in [0, 1]:
        tr_pts = train_xy[train_label == cls]
        te_pts = test_xy[test_label == cls]
        if len(tr_pts) == 0 or len(te_pts) == 0:
            continue

        tree_train = cKDTree(tr_pts)
        # nearest TRAIN point (same class) for every TEST point
        cross_dist, _ = tree_train.query(te_pts, k=1)

        # within-train baseline: nearest OTHER train point of the same class
        tree_train_self = cKDTree(tr_pts)
        self_dist, _ = tree_train_self.query(tr_pts, k=2)  # k=1 is the point itself
        self_dist = self_dist[:, 1]

        results[f"class_{cls}"] = {
            "n_train": int(len(tr_pts)),
            "n_test": int(len(te_pts)),
            "train_test_nn_dist_m": {
                "min": float(cross_dist.min()),
                "p05": float(np.percentile(cross_dist, 5)),
                "median": float(np.median(cross_dist)),
                "p95": float(np.percentile(cross_dist, 95)),
                "max": float(cross_dist.max()),
                "pct_within_30m": float((cross_dist <= 30).mean() * 100),   # 1 pixel
                "pct_within_100m": float((cross_dist <= 100).mean() * 100),
                "pct_within_500m": float((cross_dist <= 500).mean() * 100),
            },
            "within_train_nn_dist_m": {
                "min": float(self_dist.min()),
                "median": float(np.median(self_dist)),
                "p95": float(np.percentile(self_dist, 95)),
            },
        }

    # also: overall (class-agnostic) train/test nearest neighbour distances,
    # since a positive test point sitting next to a negative train point
    # (or vice versa) still shares near-identical conditioning-factor values
    tree_all = cKDTree(train_xy)
    cross_all, _ = tree_all.query(test_xy, k=1)
    results["class_agnostic"] = {
        "train_test_nn_dist_m": {
            "min": float(cross_all.min()),
            "median": float(np.median(cross_all)),
            "p95": float(np.percentile(cross_all, 95)),
            "pct_within_30m": float((cross_all <= 30).mean() * 100),
            "pct_within_100m": float((cross_all <= 100).mean() * 100),
            "pct_within_500m": float((cross_all <= 500).mean() * 100),
        }
    }

    out_path = get_path("outputs_metrics_dir") / "spatial_leakage_audit.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))
    print(f"\nSaved to {out_path}")
    return results


if __name__ == "__main__":
    run()
