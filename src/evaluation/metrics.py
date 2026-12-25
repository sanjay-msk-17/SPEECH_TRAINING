"""Class-wise metrics, speaker-level cluster bootstrap CIs, and subgroup breakdowns."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
    label_type: str = "pseudo_label_agreement",
) -> Dict[str, Any]:
    """Compute per-class and aggregate metrics across all classes.

    Explicitly tags `label_type` ('pseudo_label_agreement' vs 'expert_ground_truth')
    so pseudo-label agreement is never conflated with clinical ground truth.
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    labels = list(range(len(class_names)))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_t, y_p, labels=labels, average=None, zero_division=0
    )
    per_class: Dict[str, Dict[str, float | int]] = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_t, y_p, labels=labels)
    return {
        "label_type": label_type,
        "n_samples": int(len(y_t)),
        "accuracy": float(accuracy_score(y_t, y_p)),
        "balanced_accuracy": float(balanced_accuracy_score(y_t, y_p)),
        "macro_precision": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_t, y_p, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(y_t, y_p, average="weighted", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }


def speaker_bootstrap_confidence_intervals(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    speaker_ids: Sequence[str],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Estimate confidence intervals via cluster bootstrap resampling over speakers.

    Resamples speakers (with replacement) rather than individual overlapping
    segments, respecting intra-speaker correlation (R1.4).
    """
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    spks = np.asarray(speaker_ids)

    spk_to_indices: Dict[str, np.ndarray] = defaultdict(lambda: np.empty(0, dtype=int))
    grouped: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(spks):
        grouped[str(s)].append(idx)
    for s, idxs in grouped.items():
        spk_to_indices[s] = np.asarray(idxs, dtype=int)

    unique_spks = sorted(spk_to_indices.keys())
    if len(unique_spks) < 2:
        # Cannot meaningfully cluster-bootstrap with 1 speaker; return point estimates
        acc = float(accuracy_score(y_t, y_p))
        mf1 = float(f1_score(y_t, y_p, average="macro", zero_division=0))
        wf1 = float(f1_score(y_t, y_p, average="weighted", zero_division=0))
        return {
            "accuracy": {"mean": acc, "ci_low": acc, "ci_high": acc, "n_speakers": len(unique_spks)},
            "macro_f1": {"mean": mf1, "ci_low": mf1, "ci_high": mf1, "n_speakers": len(unique_spks)},
            "weighted_f1": {"mean": wf1, "ci_low": wf1, "ci_high": wf1, "n_speakers": len(unique_spks)},
        }

    rng = np.random.default_rng(seed)
    acc_samples: List[float] = []
    mf1_samples: List[float] = []
    wf1_samples: List[float] = []

    n_spks = len(unique_spks)
    for _ in range(n_bootstrap):
        sampled_spks = rng.choice(unique_spks, size=n_spks, replace=True)
        boot_idx = np.concatenate([spk_to_indices[s] for s in sampled_spks])
        yt_b = y_t[boot_idx]
        yp_b = y_p[boot_idx]
        acc_samples.append(float(accuracy_score(yt_b, yp_b)))
        mf1_samples.append(float(f1_score(yt_b, yp_b, average="macro", zero_division=0)))
        wf1_samples.append(float(f1_score(yt_b, yp_b, average="weighted", zero_division=0)))

    alpha = (1.0 - confidence) / 2.0
    low_q = 100.0 * alpha
    high_q = 100.0 * (1.0 - alpha)

    def _summarize(arr: List[float]) -> Dict[str, float]:
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_low": float(np.percentile(arr, low_q)),
            "ci_high": float(np.percentile(arr, high_q)),
            "n_speakers": float(n_spks),
        }

    return {
        "accuracy": _summarize(acc_samples),
        "macro_f1": _summarize(mf1_samples),
        "weighted_f1": _summarize(wf1_samples),
    }


def compute_subgroup_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    group_values: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-speaker or per-recording-condition accuracy, macro/weighted F1, and support."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    groups = np.asarray(group_values)

    results: Dict[str, Dict[str, Any]] = {}
    for g in sorted(set(str(x) for x in groups)):
        mask = groups == g
        yt_g = y_t[mask]
        yp_g = y_p[mask]
        results[g] = {
            "support": int(np.sum(mask)),
            "accuracy": float(accuracy_score(yt_g, yp_g)),
            "macro_f1": float(f1_score(yt_g, yp_g, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(yt_g, yp_g, average="weighted", zero_division=0)),
        }
    return results
