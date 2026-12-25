"""Optional pretrained speech representation baseline (Wav2Vec2 / HuBERT).

Gracefully reports availability when torch/transformers or model weights are absent,
so baseline scripts never fabricate pretrained results or crash offline environments.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np


def check_pretrained_availability(model_name: str = "facebook/wav2vec2-base") -> Tuple[bool, str]:
    """Check whether torch, torchaudio/transformers, and model weights can be loaded."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as exc:
        return False, f"Missing dependency for pretrained speech baseline: {exc}"

    return True, f"torch + transformers available (target model: {model_name})"


def extract_pretrained_embeddings(
    audio_segments: Sequence[np.ndarray],
    sr: int = 16000,
    model_name: str = "facebook/wav2vec2-base",
    batch_size: int = 8,
    local_files_only: bool = True,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Extract mean+std pooled hidden-state embeddings from a frozen pretrained speech model."""
    ok, reason = check_pretrained_availability(model_name)
    if not ok:
        return None, reason

    import torch
    from transformers import AutoFeatureExtractor, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        processor = AutoFeatureExtractor.from_pretrained(model_name, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device)
        model.eval()
    except Exception as exc:
        return None, f"Could not load pretrained weights for '{model_name}': {exc}"

    embeddings = []
    with torch.no_grad():
        for i in range(0, len(audio_segments), batch_size):
            batch = [np.asarray(seg, dtype=np.float32) for seg in audio_segments[i : i + batch_size]]
            inputs = processor(batch, sampling_rate=sr, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs).last_hidden_state
            mean_pool = outputs.mean(dim=1)
            std_pool = outputs.std(dim=1)
            pooled = torch.cat([mean_pool, std_pool], dim=-1).cpu().numpy()
            embeddings.append(pooled)

    if not embeddings:
        return np.empty((0, 0), dtype=np.float32), None
    return np.vstack(embeddings).astype(np.float32), None
