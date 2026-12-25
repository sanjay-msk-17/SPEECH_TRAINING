"""Z-score heuristic pseudo-labeler with train-only statistics and perturbation support."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

STUTTER_CLASSES: Tuple[str, ...] = (
    "Fluent Speech",
    "Block",
    "Prolongation",
    "Sound Repetition",
    "Word Repetition",
    "Interjection",
)

STUTTER_SUBTYPES: Tuple[str, ...] = (
    "Block",
    "Prolongation",
    "Sound Repetition",
    "Word Repetition",
    "Interjection",
)

# Exact feature indices in the 53-D acoustic feature vector
IDX_DELTA_MFCC_START = 13
IDX_DELTA_MFCC_END = 26
IDX_PITCH_STD = 40
IDX_ENERGY_MEAN = 41
IDX_ENERGY_STD = 42
IDX_ZCR_STD = 44
IDX_BW_STD = 48
IDX_FLAT_STD = 50
IDX_ROLLOFF_STD = 52

HEURISTIC_FEATURE_NAMES: Tuple[str, ...] = (
    "energy_mean",
    "energy_std",
    "pitch_std",
    "zcr_std",
    "bw_std",
    "flat_std",
    "rolloff_std",
    "delta_mfcc_abs_mean",
)

# Default linear weights matching the original _classify_stutter_segments rules:
#   Block:            -energy_mean_z - energy_std_z
#   Prolongation:     -pitch_std_z + energy_mean_z
#   Sound Repetition: +zcr_std_z + energy_std_z
#   Word Repetition:  +delta_mfcc_z + rolloff_std_z
#   Interjection:     -bw_std_z - flat_std_z
DEFAULT_SUBTYPE_WEIGHTS: Dict[str, Dict[str, float]] = {
    "Block": {"energy_mean": -1.0, "energy_std": -1.0},
    "Prolongation": {"pitch_std": -1.0, "energy_mean": 1.0},
    "Sound Repetition": {"zcr_std": 1.0, "energy_std": 1.0},
    "Word Repetition": {"delta_mfcc_abs_mean": 1.0, "rolloff_std": 1.0},
    "Interjection": {"bw_std": -1.0, "flat_std": -1.0},
}


def extract_heuristic_scalars(feature_matrix: np.ndarray) -> np.ndarray:
    """Extract the 8 scalar acoustic statistics used by the pseudo-label heuristic."""
    X = np.nan_to_num(np.asarray(feature_matrix, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    delta_abs_mean = np.mean(np.abs(X[:, IDX_DELTA_MFCC_START:IDX_DELTA_MFCC_END]), axis=1)
    return np.column_stack(
        [
            X[:, IDX_ENERGY_MEAN],
            X[:, IDX_ENERGY_STD],
            X[:, IDX_PITCH_STD],
            X[:, IDX_ZCR_STD],
            X[:, IDX_BW_STD],
            X[:, IDX_FLAT_STD],
            X[:, IDX_ROLLOFF_STD],
            delta_abs_mean,
        ]
    )


@dataclass
class ZScoreStats:
    """Mean and standard deviation fitted strictly on training stutter segments."""

    mean: np.ndarray
    std: np.ndarray


class TrainOnlyHeuristicPseudoLabeler:
    """Assigns segment-level pseudo-labels without test-set Z-score leakage.

    Unlike the original pseudo_labeling.py (which normalized across all stutter
    segments jointly), this fits Z-score statistics solely on training stutter
    segments and applies those frozen statistics to validation/test segments.
    """

    def __init__(
        self,
        subtype_weights: Optional[Dict[str, Dict[str, float]]] = None,
        margin_threshold: float = 0.0,
        class_offsets: Optional[Dict[str, float]] = None,
    ) -> None:
        self.subtype_weights = subtype_weights or DEFAULT_SUBTYPE_WEIGHTS
        self.margin_threshold = float(margin_threshold)
        self.class_offsets = class_offsets or {}
        self.stats_: Optional[ZScoreStats] = None

    def fit(
        self,
        X_train: np.ndarray,
        metadata_train: Sequence[Dict[str, Any]],
    ) -> "TrainOnlyHeuristicPseudoLabeler":
        """Compute Z-score mean and std from training stutter segments only."""
        stutter_mask = np.array([m["category"] != "fluent" for m in metadata_train], dtype=bool)
        if not np.any(stutter_mask):
            raise ValueError("Cannot fit stutter heuristic: no stutter segments in training split.")

        scalars = extract_heuristic_scalars(X_train[stutter_mask])
        mean = np.mean(scalars, axis=0)
        std = np.std(scalars, axis=0)
        std = np.where(std < 1e-10, 1.0, std)
        self.stats_ = ZScoreStats(mean=mean, std=std)
        return self

    def score_subtypes(self, X: np.ndarray) -> np.ndarray:
        """Return (N, 5) heuristic score matrix corresponding to STUTTER_SUBTYPES."""
        if self.stats_ is None:
            raise RuntimeError("Pseudo-labeler must be fitted on training stutter segments first.")

        scalars = extract_heuristic_scalars(X)
        z = (scalars - self.stats_.mean) / self.stats_.std
        feat_to_col = {name: idx for idx, name in enumerate(HEURISTIC_FEATURE_NAMES)}

        scores = np.zeros((len(X), len(STUTTER_SUBTYPES)), dtype=np.float64)
        for col_idx, subtype in enumerate(STUTTER_SUBTYPES):
            weights = self.subtype_weights[subtype]
            s = np.zeros(len(X), dtype=np.float64)
            for feat_name, w in weights.items():
                s += float(w) * z[:, feat_to_col[feat_name]]
            s += float(self.class_offsets.get(subtype, 0.0))
            scores[:, col_idx] = s
        return scores

    def transform(
        self,
        X: np.ndarray,
        metadata_list: Sequence[Dict[str, Any]],
        return_margins: bool = False,
    ) -> List[str] | Tuple[List[str], np.ndarray]:
        """Assign segment pseudo-labels; marks ambiguous stutter segments if margin < threshold."""
        scores = self.score_subtypes(X)
        sorted_scores = np.sort(scores, axis=1)
        margins = sorted_scores[:, -1] - sorted_scores[:, -2]
        top_idx = np.argmax(scores, axis=1)

        labels: List[str] = []
        for i, meta in enumerate(metadata_list):
            if meta["category"] == "fluent":
                labels.append("Fluent Speech")
            elif self.margin_threshold > 0.0 and margins[i] < self.margin_threshold:
                labels.append("Ambiguous")
            else:
                labels.append(STUTTER_SUBTYPES[int(top_idx[i])])

        if return_margins:
            return labels, margins
        return labels

    def fit_transform(
        self,
        X_train: np.ndarray,
        metadata_train: Sequence[Dict[str, Any]],
    ) -> List[str]:
        return self.fit(X_train, metadata_train).transform(X_train, metadata_train)
