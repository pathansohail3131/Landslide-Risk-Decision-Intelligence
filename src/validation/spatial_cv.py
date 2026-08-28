"""Spatial block cross-validation.

Rationale (see outputs/metrics/spatial_leakage_audit.json, produced by
scripts/spatial_leakage_audit.py): the locked train/test split is a plain
label-stratified random split with no spatial awareness. Measured nearest-
neighbour distances show landslide (class 1) points as close as 0.65 m
apart landing on opposite sides of the split, with ~27% of test positives
within 100 m of a training positive — well within the spatial
autocorrelation range of conditioning factors like slope/NDVI/TWI. Plain
stratified CV during model development inherits the same problem at the
fold level.

Method chosen: spatial block K-Means CV (following the general approach of
Roberts et al. 2017 and the R `blockCV` package's clustering method).
Point locations (X, Y in EPSG:32643 metres) are clustered into
`n_blocks` compact spatial blocks via K-Means; blocks (never individual
points) are then greedily assigned whole to one of `n_splits` folds,
balancing the running positive-class count per fold. This guarantees
every point in a block is validated together, so a fold's validation set
is never a few metres from its training set the way plain stratified CV's
folds are.

n_blocks=40 with n_splits=5 (~8 blocks, ~99 points per fold) was chosen so
blocks are small enough to leave contiguous training coverage across the
district, but large enough that spatially clustered landslide sites don't
each become their own single-point block (which would just reproduce
plain random CV at the block level).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


class SpatialBlockKFold:
    """scikit-learn-compatible CV splitter using spatial block K-Means."""

    def __init__(self, n_splits: int = 5, n_blocks: int = 40, random_state: int = 42):
        if n_blocks < n_splits:
            raise ValueError("n_blocks must be >= n_splits")
        self.n_splits = n_splits
        self.n_blocks = n_blocks
        self.random_state = random_state

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def _assign_blocks_to_folds(self, block_ids: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Greedily assign each spatial block to one fold, balancing the
        running positive-class (and total) count across folds so every
        fold's validation set stays roughly label-representative despite
        being spatially contiguous.
        """
        unique_blocks = np.unique(block_ids)
        block_stats = []
        for b in unique_blocks:
            mask = block_ids == b
            block_stats.append((b, int(mask.sum()), int(y[mask].sum())))
        # largest / most-positive blocks placed first (harder to balance later)
        block_stats.sort(key=lambda t: (t[2], t[1]), reverse=True)

        fold_totals = np.zeros(self.n_splits, dtype=int)
        fold_pos = np.zeros(self.n_splits, dtype=int)
        block_to_fold = {}
        for b, n_total, n_pos in block_stats:
            # assign to whichever fold currently has the fewest positives
            # (tie-broken by fewest total points)
            fold_idx = int(np.lexsort((fold_totals, fold_pos))[0])
            block_to_fold[b] = fold_idx
            fold_totals[fold_idx] += n_total
            fold_pos[fold_idx] += n_pos

        fold_of_point = np.array([block_to_fold[b] for b in block_ids])
        return fold_of_point

    def split(self, X, y, groups=None):
        """X is ignored for clustering; `groups` MUST be the (X, Y) coordinate
        array (n_samples, 2) in a projected CRS (metres). y is the binary label,
        used only for fold-balancing, never for the spatial clustering itself.
        """
        if groups is None:
            raise ValueError("SpatialBlockKFold.split requires groups=coords (N,2) array")
        coords = np.asarray(groups)
        y = np.asarray(y)
        if coords.shape[0] != y.shape[0]:
            raise ValueError("coords and y must have the same length")

        km = KMeans(n_clusters=self.n_blocks, random_state=self.random_state, n_init=10)
        block_ids = km.fit_predict(coords)

        fold_of_point = self._assign_blocks_to_folds(block_ids, y)

        indices = np.arange(len(y))
        for fold in range(self.n_splits):
            val_mask = fold_of_point == fold
            train_idx = indices[~val_mask]
            val_idx = indices[val_mask]
            yield train_idx, val_idx
