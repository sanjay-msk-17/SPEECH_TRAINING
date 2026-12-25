"""Audio loading, VAD silence removal, and provenance-preserving segmentation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf

from src.data.manifest import RecordingEntry

DEFAULT_SR = 16000
DEFAULT_TOP_DB = 25
DEFAULT_SEGMENT_DURATION = 3.0
DEFAULT_OVERLAP = 0.5
DEFAULT_MIN_TAIL_FRACTION = 0.3


def load_audio_file(
    filepath: str | os.PathLike[str],
    target_sr: int = DEFAULT_SR,
) -> Tuple[Optional[np.ndarray], Optional[int]]:
    """Load WAV/MP3/M4A/FLAC audio as peak-normalized mono float32 at target_sr."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    samples: Optional[np.ndarray] = None
    sr: Optional[int] = None

    # Prefer soundfile for WAV/FLAC (fast, no ffmpeg subprocess overhead)
    if path.suffix.lower() in {".wav", ".flac"}:
        try:
            data, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = np.mean(data, axis=1)
            if orig_sr != target_sr:
                data = librosa.resample(data, orig_sr=orig_sr, target_sr=target_sr)
            samples = data.astype(np.float32)
            sr = target_sr
        except Exception:
            samples = None

    if samples is None:
        from pydub import AudioSegment

        fmt = path.suffix.lower().lstrip(".")
        audio_seg = AudioSegment.from_file(str(path), format=fmt)
        if audio_seg.channels > 1:
            audio_seg = audio_seg.set_channels(1)
        if audio_seg.frame_rate != target_sr:
            audio_seg = audio_seg.set_frame_rate(target_sr)
        raw = np.array(audio_seg.get_array_of_samples(), dtype=np.float32)
        samples = raw
        sr = target_sr

    if samples is None or len(samples) == 0:
        return None, None

    max_val = float(np.max(np.abs(samples)))
    if max_val > 0.0:
        samples = (samples / max_val).astype(np.float32)
    return samples, sr


def remove_silence(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    top_db: int = DEFAULT_TOP_DB,
) -> np.ndarray:
    """Remove silent regions using librosa energy thresholding and concatenate speech."""
    if len(audio) == 0:
        return audio
    intervals = librosa.effects.split(audio, top_db=top_db)
    if len(intervals) == 0:
        return audio
    return np.concatenate([audio[start:end] for start, end in intervals]).astype(np.float32)


def segment_audio(
    audio: np.ndarray,
    sr: int = DEFAULT_SR,
    segment_duration: float = DEFAULT_SEGMENT_DURATION,
    overlap: float = DEFAULT_OVERLAP,
    min_tail_fraction: float = DEFAULT_MIN_TAIL_FRACTION,
) -> List[Tuple[np.ndarray, float, float]]:
    """Slice audio into fixed overlapping windows, returning (samples, start_sec, end_sec)."""
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")
    segment_samples = int(round(segment_duration * sr))
    hop_samples = max(1, int(round(segment_samples * (1.0 - overlap))))

    windows: List[Tuple[np.ndarray, float, float]] = []
    start = 0
    while start + segment_samples <= len(audio):
        end = start + segment_samples
        windows.append((audio[start:end].astype(np.float32), start / sr, end / sr))
        start += hop_samples

    remaining = len(audio) - start
    if start < len(audio) and remaining > segment_samples * min_tail_fraction:
        padded = np.zeros(segment_samples, dtype=np.float32)
        padded[:remaining] = audio[start:]
        windows.append((padded, start / sr, len(audio) / sr))

    return windows


def segment_corpus(
    manifest: Sequence[RecordingEntry],
    target_sr: int = DEFAULT_SR,
    vad_top_db: int = DEFAULT_TOP_DB,
    segment_duration: float = DEFAULT_SEGMENT_DURATION,
    overlap: float = DEFAULT_OVERLAP,
    min_tail_fraction: float = DEFAULT_MIN_TAIL_FRACTION,
) -> Tuple[List[Dict[str, Any]], List[int]]:
    """Load, VAD-filter, and segment every recording while preserving speaker provenance."""
    all_segments: List[Dict[str, Any]] = []
    lengths: List[int] = []
    global_idx = 0

    for entry in manifest:
        audio, sr = load_audio_file(entry.filepath, target_sr=target_sr)
        if audio is None or sr is None:
            continue
        speech_audio = remove_silence(audio, sr=sr, top_db=vad_top_db)
        windows = segment_audio(
            speech_audio,
            sr=sr,
            segment_duration=segment_duration,
            overlap=overlap,
            min_tail_fraction=min_tail_fraction,
        )
        if not windows:
            continue

        lengths.append(len(windows))
        for seg_idx, (samples, start_sec, end_sec) in enumerate(windows):
            all_segments.append(
                {
                    "segment": samples,
                    "sr": sr,
                    "segment_id": f"segment_{global_idx:05d}",
                    "segment_idx": seg_idx,
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "category": entry.category,
                    "source_file": entry.filename,
                    "recording_id": entry.recording_id,
                    "speaker_id": entry.speaker_id,
                    "recording_group": entry.recording_group,
                    "recording_condition": entry.recording_condition,
                    "language": entry.language,
                    "accent": entry.accent,
                }
            )
            global_idx += 1

    return all_segments, lengths
