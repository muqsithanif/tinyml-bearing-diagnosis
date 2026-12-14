"""Scores reported in the results, with uncertainty taken over bearings.

Windows from one bearing are strongly correlated, so a confidence interval that
resamples windows would be far too narrow. The bootstrap here resamples whole
test bearings within each class (cluster bootstrap) and recomputes the score.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score


def scores(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> dict:
    labels = list(range(n_classes))
    return {
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def per_bearing_accuracy(y_true, y_pred, bearing) -> dict:
    return {b: float((y_pred[bearing == b] == y_true[bearing == b]).mean()) for b in np.unique(bearing)}


def recording_vote(y_pred: np.ndarray, proba: np.ndarray, recording: np.ndarray):
    """One decision per recording: mean of window probabilities."""
    recs = np.unique(recording)
    out = np.empty(len(recs), dtype=int)
    for i, r in enumerate(recs):
        out[i] = proba[recording == r].mean(axis=0).argmax()
    return recs, out


def bootstrap_over_bearings(y_true, y_pred, bearing, metric="macro_f1", n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    by_class = {}
    for b in np.unique(bearing):
        by_class.setdefault(int(y_true[bearing == b][0]), []).append(b)
    idx_of = {b: np.flatnonzero(bearing == b) for b in np.unique(bearing)}
    vals = []
    for _ in range(n_boot):
        chosen = [rng.choice(bs) for bs in by_class.values() for _ in range(len(bs))]
        idx = np.concatenate([idx_of[b] for b in chosen])
        vals.append(scores(y_true[idx], y_pred[idx])[metric])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)
