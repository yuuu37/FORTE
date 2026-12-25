"""Macro ROC-AUC on neural or fused classification scores."""
import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores)
    if labels.ndim != 2 or labels.shape != scores.shape:
        raise ValueError("Expected aligned matrices [molecules, tasks]")
    if not np.isin(labels, [-1, 0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Use -1 for missing labels and finite scores")
    values = []
    for y, score in zip(labels.T, scores.T):
        keep = y != -1
        if np.unique(y[keep]).size == 2:
            values.append(roc_auc_score(y[keep], score[keep]))
    if not values:
        raise ValueError("No task contains both classes")
    return float(np.mean(values))
