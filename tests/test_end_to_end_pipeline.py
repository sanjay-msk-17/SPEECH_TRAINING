"""End-to-end integration test on synthetic multi-speaker corpus (software verification only)."""

from __future__ import annotations

import numpy as np

from experiments.common import run_single_split_pipeline
from src.config import load_config
from src.data.splits import create_speaker_independent_split


def test_end_to_end_leakage_free_pipeline_on_synthetic_fixture():
    cfg = load_config()
    cfg["hmm"]["n_iter"] = 20
    cfg["svm"]["cv_folds"] = 2
    cfg["svm"]["param_grid"] = {"C": [1.0], "gamma": ["scale"], "kernel": ["linear"]}
    cfg["evaluation"]["bootstrap_iterations"] = 20

    rng = np.random.default_rng(42)
    # 8 speakers (4 fluent, 4 stutter), 12 segments each = 96 segments
    features = []
    metadata = []
    seg_idx = 0
    for spk_num in range(8):
        cat = "fluent" if spk_num < 4 else "stutter"
        spk_id = f"spk_{spk_num:02d}"
        fname = f"{spk_id}_rec.wav"
        for i in range(12):
            vec = rng.normal(loc=0.5 if cat == "fluent" else -0.5, scale=1.0, size=53).astype(np.float32)
            # Inject variation in heuristic channels so all stutter subtypes appear
            if cat == "stutter":
                subtype_slot = i % 5
                if subtype_slot == 0:
                    vec[41] -= 3.0; vec[42] -= 3.0
                elif subtype_slot == 1:
                    vec[40] -= 3.0; vec[41] += 3.0
                elif subtype_slot == 2:
                    vec[44] += 3.0; vec[42] += 3.0
                elif subtype_slot == 3:
                    vec[13:26] += 3.0; vec[52] += 3.0
                else:
                    vec[48] -= 3.0; vec[50] -= 3.0
            features.append(vec)
            metadata.append(
                {
                    "segment_id": f"segment_{seg_idx:05d}",
                    "segment_idx": i,
                    "category": cat,
                    "source_file": fname,
                    "speaker_id": spk_id,
                    "recording_group": spk_id,
                    "recording_condition": "synthetic_test_fixture",
                }
            )
            seg_idx += 1

    X = np.vstack(features)
    split = create_speaker_independent_split(metadata, test_size=0.25, seed=42)
    res = run_single_split_pipeline(
        features=X,
        metadata=metadata,
        train_indices=split.train_indices,
        test_indices=split.test_indices,
        cfg=cfg,
        n_states=4,
        scale_hmm=True,
        feature_mode="hybrid",
        seed=42,
    )
    assert set(res["train_speakers"]).isdisjoint(res["test_speakers"])
    assert 0.0 <= res["metrics"]["accuracy"] <= 1.0
    assert 0.0 <= res["calibration"]["ece"] <= 1.0
    assert res["n_train_segments"] + res["n_test_segments"] == 96
