"""Tests for audio preprocessing, 53-D acoustic feature extraction, and perturbations."""

from __future__ import annotations

import numpy as np
import soundfile as sf

from src.features.acoustic import ACOUSTIC_DIM, FEATURE_NAMES, extract_acoustic_features
from src.preprocessing.audio import load_audio_file, remove_silence, segment_audio
from src.robustness.perturbations import add_gaussian_noise_snr, shift_segment_boundary


def test_audio_segmentation_and_53d_features(tmp_path):
    sr = 16000
    t = np.linspace(0, 5.0, 5 * sr, endpoint=False)
    signal = (0.3 * np.sin(2 * np.pi * 180 * t) + 0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    # Insert 0.5s silence at the start
    signal[: sr // 2] = 0.0

    wav_path = tmp_path / "sample.wav"
    sf.write(wav_path, signal, sr)

    loaded, loaded_sr = load_audio_file(wav_path, target_sr=sr)
    assert loaded is not None and loaded_sr == sr
    assert np.max(np.abs(loaded)) <= 1.0001

    speech = remove_silence(loaded, sr=sr, top_db=25)
    assert len(speech) < len(loaded)

    windows = segment_audio(speech, sr=sr, segment_duration=3.0, overlap=0.5)
    assert len(windows) >= 1
    seg0, s0, e0 = windows[0]
    assert len(seg0) == 3 * sr
    assert e0 > s0

    feat = extract_acoustic_features(seg0, sr=sr)
    assert feat.shape == (ACOUSTIC_DIM,) == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(feat))


def test_silent_segment_returns_zero_vector_and_perturbations_preserve_shape():
    sr = 16000
    silent = np.zeros(3 * sr, dtype=np.float32)
    feat = extract_acoustic_features(silent, sr=sr)
    assert feat.shape == (53,)
    assert np.all(feat == 0.0)

    t = np.linspace(0, 3.0, 3 * sr, endpoint=False)
    sig = (0.4 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    noisy = add_gaussian_noise_snr(sig, snr_db=10.0, seed=42)
    shifted = shift_segment_boundary(sig, sr=sr, shift_sec=0.25)
    assert noisy.shape == sig.shape
    assert shifted.shape == sig.shape
    assert np.allclose(shifted[: int(0.25 * sr)], 0.0)
