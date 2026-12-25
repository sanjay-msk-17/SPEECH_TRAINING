"""Tests for classification metrics, speaker-level bootstrap CIs, ECE, profiling, and SLP validation."""

from __future__ import annotations

import numpy as np

from src.evaluation.calibration import compute_ece_and_brier
from src.evaluation.label_validation import (
    compare_pseudo_vs_expert_labels,
    export_annotation_template,
    load_expert_annotations,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_subgroup_metrics,
    speaker_bootstrap_confidence_intervals,
)
from src.evaluation.profiling import profile_inference


def test_metrics_bootstrap_and_calibration():
    y_true = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 0, 1, 2, 2, 2, 0, 1, 1, 0, 1, 2])
    speakers = ["s1", "s1", "s1", "s2", "s2", "s2", "s3", "s3", "s3", "s4", "s4", "s4"]
    probs = np.eye(3)[y_pred] * 0.8 + 0.2 / 3.0

    m = compute_classification_metrics(y_true, y_pred, ["A", "B", "C"])
    assert 0.0 <= m["macro_f1"] <= 1.0
    assert m["n_samples"] == 12
    assert m["label_type"] == "pseudo_label_agreement"

    ci = speaker_bootstrap_confidence_intervals(y_true, y_pred, speakers, n_bootstrap=200, seed=42)
    assert ci["macro_f1"]["ci_low"] <= ci["macro_f1"]["mean"] <= ci["macro_f1"]["ci_high"]

    sub = compute_subgroup_metrics(y_true, y_pred, speakers)
    assert set(sub.keys()) == {"s1", "s2", "s3", "s4"}

    cal = compute_ece_and_brier(y_true, probs, n_bins=5)
    assert 0.0 <= cal["ece"] <= 1.0
    assert 0.0 <= cal["brier_score"] <= 2.0


def test_profiling_and_slp_annotation_roundtrip(tmp_path):
    perf = profile_inference(lambda x: x * 2, [1.0] * 15, warmup_runs=3)
    assert perf["n_runs"] == 15
    assert perf["latency_median_ms"] <= perf["latency_p95_ms"]

    metas = [
        {"segment_id": "seg_0", "source_file": "a.wav", "speaker_id": "s1"},
        {"segment_id": "seg_1", "source_file": "a.wav", "speaker_id": "s1"},
        {"segment_id": "seg_2", "source_file": "b.wav", "speaker_id": "s2"},
    ]
    template = export_annotation_template(metas, tmp_path / "ann.csv")
    assert template.exists()

    ann_csv = tmp_path / "filled.csv"
    ann_csv.write_text(
        "segment_id,expert_label\nseg_0,Fluent Speech\nseg_1,Block\nseg_2,Prolongation\n",
        encoding="utf-8",
    )
    expert = load_expert_annotations(ann_csv)
    comp = compare_pseudo_vs_expert_labels(
        ["seg_0", "seg_1", "seg_2"],
        ["Fluent Speech", "Block", "Interjection"],
        expert,
        class_names=["Fluent Speech", "Block", "Prolongation", "Interjection"],
    )
    assert comp["n_annotated_segments"] == 3
    assert abs(comp["overall_agreement"] - 2.0 / 3.0) < 1e-6
    assert -1.0 <= comp["cohens_kappa"] <= 1.0
