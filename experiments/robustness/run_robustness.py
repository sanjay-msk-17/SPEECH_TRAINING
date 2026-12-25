"""Robustness perturbations (SNR noise, boundary shifts) and deployment profiling (R2.5)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from experiments.common import (
    DatasetUnavailableError,
    load_corpus_features_and_metadata,
    run_single_split_pipeline,
)
from src.config import get_logger, load_config
from src.data.splits import create_speaker_independent_split
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.profiling import profile_inference
from src.evaluation.reporting import save_csv_table, save_json_result
from src.features.acoustic import compute_subset_lengths, extract_acoustic_features
from src.models.svm import build_feature_representation
from src.robustness.perturbations import add_gaussian_noise_snr, shift_segment_boundary

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run robustness perturbations and latency/memory profiling.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["random_seed"])

    try:
        features, metadata, raw_segments, _ = load_corpus_features_and_metadata(cfg, require_audio_segments=True)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result({"status": "BLOCKED", "reason": str(exc)}, results_dir / "metrics" / "robustness_status.json")
        return 2

    assert raw_segments is not None
    split = create_speaker_independent_split(metadata, test_size=float(cfg["svm"]["test_size"]), seed=seed)
    res = run_single_split_pipeline(
        features=features,
        metadata=metadata,
        train_indices=split.train_indices,
        test_indices=split.test_indices,
        cfg=cfg,
        n_states=int(cfg["hmm"]["n_states"]),
        scale_hmm=bool(cfg["hmm"]["scale_features"]),
        feature_mode="hybrid",
        seed=seed,
    )
    art = res["_artifacts"]
    hmm = art["hmm"]
    labeler = art["labeler"]
    svm_res = art["svm_result"]

    te_ord, te_lengths = compute_subset_lengths(metadata, split.test_indices)
    meta_te = [metadata[i] for i in te_ord]
    y_ref = svm_res.label_encoder.transform(labeler.transform(features[te_ord], meta_te))
    class_names = list(svm_res.label_encoder.classes_)
    sr = int(cfg["audio"]["target_sr"])
    n_mfcc = int(cfg["features"]["n_mfcc"])

    def _eval_perturbed(audio_list: List[np.ndarray]) -> Dict[str, Any]:
        feats = np.vstack([extract_acoustic_features(a, sr=sr, n_mfcc=n_mfcc) for a in audio_list]).astype(np.float32)
        posts = hmm.predict_posteriors(feats, lengths=te_lengths)
        hyb = build_feature_representation(feats, posts, mode="hybrid")
        preds = svm_res.model.predict(svm_res.scaler.transform(hyb))
        return compute_classification_metrics(y_ref, preds, class_names=class_names)

    te_audio = [raw_segments[i]["segment"] for i in te_ord]
    perturbation_rows: List[Dict[str, Any]] = [
        {
            "condition": "clean",
            "accuracy": round(res["metrics"]["accuracy"], 4),
            "macro_f1": round(res["metrics"]["macro_f1"], 4),
            "weighted_f1": round(res["metrics"]["weighted_f1"], 4),
        }
    ]

    for snr in cfg["robustness"]["snr_levels_db"]:
        noisy = [add_gaussian_noise_snr(a, snr_db=float(snr), seed=seed + idx) for idx, a in enumerate(te_audio)]
        m = _eval_perturbed(noisy)
        perturbation_rows.append(
            {
                "condition": f"noise_snr_{snr}dB",
                "accuracy": round(m["accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
            }
        )

    for shift in cfg["robustness"]["boundary_shifts_sec"]:
        shifted = [shift_segment_boundary(a, sr=sr, shift_sec=float(shift)) for a in te_audio]
        m = _eval_perturbed(shifted)
        perturbation_rows.append(
            {
                "condition": f"boundary_shift_{shift:+.2f}s",
                "accuracy": round(m["accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
            }
        )

    def _end_to_end_single_segment(audio_seg: np.ndarray) -> int:
        f = extract_acoustic_features(audio_seg, sr=sr, n_mfcc=n_mfcc).reshape(1, -1)
        p = hmm.predict_posteriors(f, lengths=[1])
        hyb = build_feature_representation(f, p, mode="hybrid")
        return int(svm_res.model.predict(svm_res.scaler.transform(hyb))[0])

    perf = profile_inference(
        _end_to_end_single_segment,
        te_audio[: min(100, len(te_audio))],
        warmup_runs=int(cfg["evaluation"]["latency_warmup_runs"]),
    )

    save_csv_table(perturbation_rows, results_dir / "tables" / "robustness_perturbations.csv")
    save_json_result(
        {"perturbations": perturbation_rows, "profiling": perf, "calibration": res["calibration"]},
        results_dir / "metrics" / "robustness_and_deployment.json",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
