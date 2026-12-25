"""53-dimensional acoustic feature extraction and sequence-aware caching."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import librosa
import numpy as np

N_MFCC = 13
ACOUSTIC_DIM = 53

FEATURE_NAMES: List[str] = (
    [f"mfcc_mean_{i}" for i in range(N_MFCC)]
    + [f"delta_mfcc_mean_{i}" for i in range(N_MFCC)]
    + [f"delta2_mfcc_mean_{i}" for i in range(N_MFCC)]
    + [
        "pitch_mean",
        "pitch_std",
        "energy_mean",
        "energy_std",
        "zcr_mean",
        "zcr_std",
        "spectral_centroid_mean",
        "spectral_centroid_std",
        "spectral_bandwidth_mean",
        "spectral_bandwidth_std",
        "spectral_flatness_mean",
        "spectral_flatness_std",
        "spectral_rolloff_mean",
        "spectral_rolloff_std",
    ]
)


def extract_acoustic_features(
    audio_segment: np.ndarray,
    sr: int = 16000,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """Extract the 53-dimensional acoustic feature vector from a speech segment.

    Layout (53 features total):
        - [0:13]  MFCC means (13)
        - [13:26] Delta MFCC means (13)
        - [26:39] Delta-Delta MFCC means (13)
        - [39:41] Pitch F0 (pYIN C2-C7) mean, std (2)
        - [41:43] RMS energy mean, std (2)
        - [43:45] Zero crossing rate mean, std (2)
        - [45:47] Spectral centroid mean, std (2)
        - [47:49] Spectral bandwidth mean, std (2)
        - [49:51] Spectral flatness mean, std (2)
        - [51:53] Spectral rolloff mean, std (2)
    """
    y = np.asarray(audio_segment, dtype=np.float32)
    if len(y) < int(sr * 0.1) or float(np.max(np.abs(y))) < 1e-6:
        return np.zeros(ACOUSTIC_DIM, dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc, axis=1)
    delta_mfcc_mean = np.mean(librosa.feature.delta(mfcc), axis=1)
    delta2_mfcc_mean = np.mean(librosa.feature.delta(mfcc, order=2), axis=1)

    try:
        f0, _, _ = librosa.pyin(
            y,
            fmin=librosa.note_to_hz("C2"),
            fmax=librosa.note_to_hz("C7"),
            sr=sr,
        )
        f0_clean = f0[~np.isnan(f0)]
        pitch_mean = float(np.mean(f0_clean)) if len(f0_clean) > 0 else 0.0
        pitch_std = float(np.std(f0_clean)) if len(f0_clean) > 0 else 0.0
    except Exception:
        pitch_mean, pitch_std = 0.0, 0.0

    rms = librosa.feature.rms(y=y)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    sc = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    bw = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    flat = librosa.feature.spectral_flatness(y=y)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]

    vec = np.concatenate(
        [
            mfcc_mean,
            delta_mfcc_mean,
            delta2_mfcc_mean,
            [
                pitch_mean,
                pitch_std,
                float(np.mean(rms)),
                float(np.std(rms)),
                float(np.mean(zcr)),
                float(np.std(zcr)),
                float(np.mean(sc)),
                float(np.std(sc)),
                float(np.mean(bw)),
                float(np.std(bw)),
                float(np.mean(flat)),
                float(np.std(flat)),
                float(np.mean(rolloff)),
                float(np.std(rolloff)),
            ],
        ]
    ).astype(np.float32)

    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def compute_sequence_lengths(metadata_list: Sequence[Dict[str, Any]]) -> List[int]:
    """Compute contiguous recording sequence lengths summing to len(metadata_list)."""
    if not metadata_list:
        return []
    lengths: List[int] = []
    current_file = metadata_list[0]["source_file"]
    count = 0
    for meta in metadata_list:
        if meta["source_file"] == current_file:
            count += 1
        else:
            lengths.append(count)
            current_file = meta["source_file"]
            count = 1
    lengths.append(count)
    return lengths


def compute_subset_lengths(
    metadata_list: Sequence[Dict[str, Any]],
    indices: Sequence[int] | np.ndarray,
) -> Tuple[np.ndarray, List[int]]:
    """Order subset indices contiguously by source_file/segment_idx and return HMM sequence lengths."""
    ordered = sorted(
        (int(i) for i in indices),
        key=lambda i: (metadata_list[i]["source_file"], int(metadata_list[i].get("segment_idx", i))),
    )
    sub_meta = [metadata_list[i] for i in ordered]
    return np.asarray(ordered, dtype=int), compute_sequence_lengths(sub_meta)


def load_cached_features_with_manifest(
    cache_dir: str | os.PathLike[str],
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[int]]:
    """Load existing feature_cache/*.pkl files and enrich missing speaker/condition fields."""
    from src.data.manifest import infer_speaker_and_condition

    cache_path = Path(cache_dir)
    if not cache_path.exists():
        return np.empty((0, ACOUSTIC_DIM), dtype=np.float32), [], []

    files = sorted(p for p in cache_path.iterdir() if p.suffix == ".pkl")
    if not files:
        return np.empty((0, ACOUSTIC_DIM), dtype=np.float32), [], []

    feats: List[np.ndarray] = []
    metas: List[Dict[str, Any]] = []
    for p in files:
        item = joblib.load(p)
        vec = np.nan_to_num(np.asarray(item["feature_vector"], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        meta = dict(item["metadata"])
        if "speaker_id" not in meta or "recording_condition" not in meta:
            inferred = infer_speaker_and_condition(meta["source_file"], meta.get("category", "unknown"))
            meta.setdefault("speaker_id", inferred["speaker_id"])
            meta.setdefault("recording_group", inferred["recording_group"])
            meta.setdefault("recording_condition", inferred["recording_condition"])
        feats.append(vec)
        metas.append(meta)

    matrix = np.vstack(feats).astype(np.float32)
    lengths = compute_sequence_lengths(metas)
    return matrix, metas, lengths
