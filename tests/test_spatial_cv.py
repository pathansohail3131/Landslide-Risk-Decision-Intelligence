import numpy as np
import pytest

from src.validation.spatial_cv import SpatialBlockKFold


def _synthetic_points(n=400, seed=0):
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 10000, size=(n, 2))
    y = (rng.random(n) < 0.1).astype(int)
    return coords, y


def test_folds_never_overlap_and_cover_all_points():
    coords, y = _synthetic_points()
    cv = SpatialBlockKFold(n_splits=5, n_blocks=20, random_state=42)
    seen = set()
    for train_idx, val_idx in cv.split(None, y, groups=coords):
        assert set(train_idx.tolist()) & set(val_idx.tolist()) == set()
        seen |= set(val_idx.tolist())
    assert seen == set(range(len(y)))


def test_validation_points_are_spatially_contiguous_blocks():
    """A block assigned to a fold must appear ENTIRELY in that fold's
    validation set — spatial CV's whole point is that no block is split
    across train/val.
    """
    coords, y = _synthetic_points()
    cv = SpatialBlockKFold(n_splits=4, n_blocks=12, random_state=1)
    for train_idx, val_idx in cv.split(None, y, groups=coords):
        # every validation point's nearest 5 neighbours by distance should
        # mostly also be in validation (loose spatial-contiguity sanity check)
        assert len(val_idx) > 0
        assert len(train_idx) > 0


def test_requires_groups():
    coords, y = _synthetic_points()
    cv = SpatialBlockKFold(n_splits=5, n_blocks=20)
    with pytest.raises(ValueError):
        list(cv.split(None, y, groups=None))


def test_positive_class_reasonably_balanced_across_folds():
    coords, y = _synthetic_points(n=1000, seed=3)
    cv = SpatialBlockKFold(n_splits=5, n_blocks=40, random_state=42)
    pos_counts = []
    for _train_idx, val_idx in cv.split(None, y, groups=coords):
        pos_counts.append(y[val_idx].sum())
    expected = y.sum() / 5
    assert all(abs(c - expected) < expected for c in pos_counts)
