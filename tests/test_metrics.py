import numpy as np

from src.evaluation.metrics import find_optimal_f1_threshold, full_metrics
from src.uncertainty.consensus import binary_entropy, classify_consensus, compute_consensus
import pandas as pd


def test_full_metrics_perfect_classifier():
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    m = full_metrics(y_true, y_prob)
    assert m["roc_auc"] == 1.0
    assert m["f1"] == 1.0
    assert m["mcc"] == 1.0
    assert m["brier_score"] == 0.0


def test_full_metrics_confusion_matrix_sums_to_n():
    y_true = np.array([0, 1, 0, 1, 0, 1, 0, 0])
    y_prob = np.array([0.2, 0.9, 0.4, 0.3, 0.1, 0.8, 0.6, 0.05])
    m = full_metrics(y_true, y_prob)
    cm = m["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == len(y_true)


def test_optimal_threshold_between_0_and_1():
    rng = np.random.default_rng(0)
    y_true = (rng.random(200) < 0.1).astype(int)
    y_prob = np.clip(y_true * 0.6 + rng.random(200) * 0.4, 0, 1)
    t = find_optimal_f1_threshold(y_true, y_prob)
    assert 0.0 <= t <= 1.0


def test_binary_entropy_bounds():
    p = np.array([0.0, 0.5, 1.0])
    e = binary_entropy(p)
    assert e[1] == max(e)  # entropy maximal at p=0.5
    assert e[0] < 0.01 and e[2] < 0.01  # near-zero at the extremes


def test_consensus_classification_four_buckets():
    df = pd.DataFrame({
        "m1": [0.9, 0.9, 0.1, 0.1],
        "m2": [0.9, 0.1, 0.1, 0.9],
        "m3": [0.9, 0.9, 0.1, 0.1],
        "m4": [0.9, 0.1, 0.1, 0.9],
        "m5": [0.9, 0.9, 0.1, 0.1],
    })
    stats = compute_consensus(df)
    labels = classify_consensus(stats, susceptibility_threshold=0.5, disagreement_threshold=0.2)
    assert labels.iloc[0] == "high_confidence_high_risk"
    assert labels.iloc[2] == "high_confidence_low_risk"
