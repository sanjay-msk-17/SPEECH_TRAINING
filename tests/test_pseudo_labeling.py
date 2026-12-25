"""Tests for train-only Z-score pseudo-labeling, margin abstention, and leakage isolation."""

from __future__ import annotations

import numpy as np

from src.pseudo_labeling.heuristics import (
    IDX_BW_STD,
    IDX_DELTA_MFCC_START,
    IDX_ENERGY_MEAN,
    IDX_ENERGY_STD,
    IDX_FLAT_STD,
    IDX_PITCH_STD,
    IDX_ROLLOFF_STD,
    IDX_ZCR_STD,
    TrainOnlyHeuristicPseudoLabeler,
)


def test_train_only_zscore_isolation_and_rule_assignment():
    rng = np.random.default_rng(7)
    X_train = rng.normal(0.0, 1.0, size=(20, 53)).astype(np.float32)
    meta_train = [{"category": "fluent" if i < 5 else "stutter"} for i in range(20)]

    # Craft 5 extreme test stutter vectors (1 per subtype) + 1 fluent
    X_test = np.zeros((6, 53), dtype=np.float32)
    meta_test = [{"category": "fluent"}] + [{"category": "stutter"} for _ in range(5)]

    # Block: very low energy_mean & energy_std
    X_test[1, IDX_ENERGY_MEAN] = -10.0
    X_test[1, IDX_ENERGY_STD] = -10.0
    # Prolongation: low pitch_std & high energy_mean
    X_test[2, IDX_PITCH_STD] = -10.0
    X_test[2, IDX_ENERGY_MEAN] = 10.0
    # Sound Repetition: high zcr_std & high energy_std
    X_test[3, IDX_ZCR_STD] = 10.0
    X_test[3, IDX_ENERGY_STD] = 10.0
    # Word Repetition: high delta_mfcc & high rolloff_std
    X_test[4, IDX_DELTA_MFCC_START:IDX_DELTA_MFCC_START + 13] = 10.0
    X_test[4, IDX_ROLLOFF_STD] = 10.0
    # Interjection: low bw_std & low flat_std
    X_test[5, IDX_BW_STD] = -10.0
    X_test[5, IDX_FLAT_STD] = -10.0

    labeler = TrainOnlyHeuristicPseudoLabeler().fit(X_train, meta_train)
    assert labeler.stats_ is not None
    mean_before = labeler.stats_.mean.copy()

    preds = labeler.transform(X_test, meta_test)
    assert preds == [
        "Fluent Speech",
        "Block",
        "Prolongation",
        "Sound Repetition",
        "Word Repetition",
        "Interjection",
    ]
    # Test transform must NOT modify fitted train Z-score statistics
    assert np.allclose(labeler.stats_.mean, mean_before)


def test_margin_abstention_marks_ambiguous_segments():
    X_train = np.random.default_rng(1).normal(0.0, 1.0, size=(12, 53)).astype(np.float32)
    meta_train = [{"category": "stutter"} for _ in range(12)]
    # Near-mean segment has small margin between top two scores
    X_ambig = np.tile(np.mean(X_train, axis=0), (2, 1))
    meta_te = [{"category": "fluent"}, {"category": "stutter"}]

    labeler = TrainOnlyHeuristicPseudoLabeler(margin_threshold=5.0).fit(X_train, meta_train)
    labels, margins = labeler.transform(X_ambig, meta_te, return_margins=True)
    assert labels[0] == "Fluent Speech"
    assert labels[1] == "Ambiguous"
    assert margins[1] < 5.0
