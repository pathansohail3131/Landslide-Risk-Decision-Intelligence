"""Model consensus and uncertainty quantification across the 5 base
learners.

Two distinct uncertainty signals are computed, and they are NOT conflated
(the master spec explicitly warns against implying rigorous confidence
intervals this methodology doesn't support):

  - DISAGREEMENT (std across the 5 base models' probabilities): an
    ensemble-diversity signal. Five architecturally different learners
    (2 tree-ensemble families beyond correlation, a kernel method, a
    neural net, and gradient boosting) that disagree on a point suggests
    the decision is sensitive to modeling choices — loosely, "model
    uncertainty." This is NOT a formal epistemic-uncertainty estimate
    (no Bayesian posterior, no bootstrap resampling of training data) —
    it is an empirical agreement measure across the specific 5 models
    trained here, and should be read as such.

  - ENTROPY (binary entropy of the ensemble's mean probability): reflects
    how close the *combined* prediction sits to the decision boundary
    (0.5), independent of whether the 5 models agree. A point can have
    low disagreement (all 5 models confidently say 0.5) and high entropy
    at the same time — that is a genuinely different situation from high
    disagreement (models scattered between 0.1 and 0.9, averaging to the
    same 0.5). This is closer to "data/aleatoric uncertainty" — irreducible
    class overlap in feature space — than to model uncertainty, though the
    two are not cleanly separable with point-estimate classifiers.

No bootstrap- or interval-based confidence bounds are produced: doing so
honestly would require retraining each model on resampled training sets,
which this system does not do. Consensus/uncertainty here are descriptive
ensemble-agreement statistics, not statistical confidence intervals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-12


def binary_entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def compute_consensus(base_model_probs: pd.DataFrame) -> pd.DataFrame:
    """base_model_probs: DataFrame with one column per base model's
    probability (e.g. rf_pred, xgb_pred, cb_pred, svm_pred, ann_pred).
    Returns a DataFrame of consensus/uncertainty statistics, same row order.
    """
    arr = base_model_probs.to_numpy()
    mean_p = arr.mean(axis=1)
    out = pd.DataFrame({
        "mean_prob": mean_p,
        "median_prob": np.median(arr, axis=1),
        "min_prob": arr.min(axis=1),
        "max_prob": arr.max(axis=1),
        "std_prob": arr.std(axis=1),
        "range_prob": arr.max(axis=1) - arr.min(axis=1),
        "entropy": binary_entropy(mean_p),
    })
    return out


def classify_consensus(
    consensus_df: pd.DataFrame,
    susceptibility_threshold: float = 0.5,
    disagreement_threshold: float | None = None,
) -> pd.Series:
    """Conceptual 4-way bucket from the master spec:
      high susceptibility + low disagreement  -> "high_confidence_high_risk"
      high susceptibility + high disagreement -> "uncertain_high_risk"
      low susceptibility  + low disagreement  -> "high_confidence_low_risk"
      low susceptibility  + high disagreement -> "uncertain_low_risk"

    disagreement_threshold defaults to the median observed std_prob
    (i.e. "high disagreement" = more disagreement than half the dataset) —
    a data-driven split rather than an arbitrary fixed constant, but callers
    doing raster-scale scoring should pass the value derived from the
    TRAINING set's distribution (see scripts/generate_maps.py), not
    recomputed per-raster, so the label means the same thing everywhere.
    """
    if disagreement_threshold is None:
        disagreement_threshold = float(consensus_df["std_prob"].median())

    high_susc = consensus_df["mean_prob"] >= susceptibility_threshold
    high_dis = consensus_df["std_prob"] >= disagreement_threshold

    labels = pd.Series(index=consensus_df.index, dtype=object)
    labels[high_susc & ~high_dis] = "high_confidence_high_risk"
    labels[high_susc & high_dis] = "uncertain_high_risk"
    labels[~high_susc & ~high_dis] = "high_confidence_low_risk"
    labels[~high_susc & high_dis] = "uncertain_low_risk"
    return labels
