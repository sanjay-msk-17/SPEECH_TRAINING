"""Tests for corpus manifest parsing, speaker grouping, and speaker-independent splits."""

from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from src.data.manifest import (
    build_corpus_manifest,
    infer_speaker_and_condition,
    summarize_manifest,
)
from src.data.splits import (
    create_speaker_cv_folds,
    create_speaker_independent_split,
    verify_no_leakage,
)


def test_speaker_inference_groups_uclass_and_whatsapp_chunks():
    s1 = infer_speaker_and_condition("M_0121_11y1m_1.wav", "stutter")
    s2 = infer_speaker_and_condition("M_0121_15y1m_1.wav", "stutter")
    assert s1["speaker_id"] == s2["speaker_id"] == "uclass_M_0121"
    assert s1["recording_condition"] == "uclass_clinical"

    w1 = infer_speaker_and_condition("Split_Split_AUD-20260201-WA0002_2_1.mp3", "stutter")
    w2 = infer_speaker_and_condition("Split_Split_AUD-20260201-WA0002_2_18.mp3", "stutter")
    assert w1["speaker_id"] == w2["speaker_id"]
    assert w1["recording_group"] == w2["recording_group"]


def test_manifest_and_speaker_independent_splits_prevent_leakage(tmp_path):
    fluent_dir = tmp_path / "fluent"
    stutter_dir = tmp_path / "stutter"
    fluent_dir.mkdir()
    stutter_dir.mkdir()

    sr = 16000
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.linspace(0, 1.0, sr, endpoint=False)).astype(np.float32)

    for spk in ["F_1001_20y0m_1.wav", "F_1002_22y0m_1.wav", "F_1003_24y0m_1.wav"]:
        sf.write(fluent_dir / spk, tone, sr)
    for spk in ["M_0121_11y1m_1.wav", "M_0121_15y1m_1.wav", "M_0553_10y0m_1.wav", "M_1064_47y0m_1.wav"]:
        sf.write(stutter_dir / spk, tone, sr)

    manifest = build_corpus_manifest(tmp_path, probe_durations=True)
    summary = summarize_manifest(manifest)
    assert summary["total_recordings"] == 7
    assert summary["total_speakers"] == 6  # M_0121 appears twice -> 1 speaker

    # Build synthetic segment metadata (4 segments per recording)
    metadata = []
    idx = 0
    for entry in manifest:
        for seg_i in range(4):
            metadata.append(
                {
                    "segment_id": f"segment_{idx:05d}",
                    "segment_idx": seg_i,
                    "category": entry.category,
                    "source_file": entry.filename,
                    "speaker_id": entry.speaker_id,
                    "recording_group": entry.recording_group,
                    "recording_condition": entry.recording_condition,
                }
            )
            idx += 1

    split = create_speaker_independent_split(metadata, test_size=0.3, seed=42)
    assert set(split.train_speakers).isdisjoint(split.test_speakers)
    assert set(split.train_files).isdisjoint(split.test_files)

    folds = create_speaker_cv_folds(metadata, n_splits=3, seed=42)
    assert len(folds) == 3
    for tr, te in folds:
        verify_no_leakage(tr, te, metadata)

    # Deliberately introduce speaker leakage and verify detection
    with pytest.raises(AssertionError, match="Speaker leakage"):
        verify_no_leakage([0, 1, 12], [13, 14, 15], metadata)
