"""Probability calibration metrics: Expected Calibration Error (ECE) and multiclass Brier score."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np


def compute_ece_and_brier(
    y_true: Sequence[int] | np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Compute top-label Expected Calibration Error (ECE) and multiclass Brier score."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=np.float64)
    if len(y_t) == 0:
        raise ValueError("Cannot compute calibration on empty predictions.")
    if probs.ndim != 2 or len(probs) != len(y_t):
        raise ValueError(f"Shape mismatch: y_true={y_t.shape}, y_proba={probs.shape}")

    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_t).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: List[Dict[str, float | int]] = []
    n = len(y_t)

    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
        else:
            avg_conf = 0.0
            avg_acc = 0.0
        bins_detail.append(
            {
                "bin_low": float(lo),
                "bin_high": float(hi),
                "count": count,
                "mean_confidence": avg_conf,
                "mean_accuracy": avg_acc,
            }
        )

    # Multiclass Brier score: mean squared error against one-hot targets
    n_classes = probs.shape[1]
    one_hot = np.zeros_like(probs)
    valid = (y_t >= 0) & (y_t < n_classes)
    one_hot[np.arange(n)[valid], y_t[valid]] = 1.0
    brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))

    return {
        "ece": float(ece),
        "brier_score": brier,
        "mean_confidence": float(np.mean(confidences)),
        "accuracy": float(np.mean(accuracies)),
        "n_bins": n_bins,
        "bins": bins_detail,
    }
