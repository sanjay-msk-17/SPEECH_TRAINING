"""Controlled SNR noise injection and segment boundary shift perturbations (R2.5)."""

from __future__ import annotations

import numpy as np


def add_gaussian_noise_snr(
    audio: np.ndarray,
    snr_db: float,
    seed: int = 42,
) -> np.ndarray:
    """Add white Gaussian noise calibrated to a target Signal-to-Noise Ratio (dB)."""
    x = np.asarray(audio, dtype=np.float32)
    sig_power = float(np.mean(x ** 2))
    if sig_power <= 1e-12:
        return x.copy()

    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise_power = float(np.mean(noise ** 2))
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    scale = np.sqrt(target_noise_power / max(noise_power, 1e-12))
    noisy = x + scale * noise
    peak = float(np.max(np.abs(noisy)))
    if peak > 1.0:
        noisy = noisy / peak
    return noisy.astype(np.float32)


def shift_segment_boundary(
    audio_segment: np.ndarray,
    sr: int,
    shift_sec: float,
) -> np.ndarray:
    """Simulate segment boundary misalignment by shifting window content and zero-padding."""
    x = np.asarray(audio_segment, dtype=np.float32)
    shift_samples = int(round(shift_sec * sr))
    if shift_samples == 0 or abs(shift_samples) >= len(x):
        return x.copy()

    out = np.zeros_like(x)
    if shift_samples > 0:
        out[shift_samples:] = x[:-shift_samples]
    else:
        k = -shift_samples
        out[:-k] = x[k:]
    return out
