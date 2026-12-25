"""Shared leakage-free pipeline execution and dataset loading utilities."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.config import get_logger, set_global_seed
from src.data.manifest import build_corpus_manifest, save_manifest, summarize_manifest
from src.data.splits import verify_no_leakage
from src.evaluation.calibration import compute_ece_and_brier
from src.evaluation.label_validation import (
    compare_pseudo_vs_expert_labels,
    load_expert_annotations,
)
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_subgroup_metrics,
    speaker_bootstrap_confidence_intervals,
)
from src.features.acoustic import (
    compute_subset_lengths,
    extract_acoustic_features,
    load_cached_features_with_manifest,
)
from src.hmm.model import LeakageFreeGaussianHMM
from src.models.svm import build_feature_representation, train_and_evaluate_svm
from src.preprocessing.audio import segment_corpus
from src.pseudo_labeling.heuristics import STUTTER_CLASSES, TrainOnlyHeuristicPseudoLabeler

logger = get_logger(__name__)


class DatasetUnavailableError(RuntimeError):
    """Raised when neither raw audio (data/) nor cached features (feature_cache/) exist."""


def load_corpus_features_and_metadata(
    cfg: Dict[str, Any],
    require_audio_segments: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Load raw audio segments + 53-D features, or cached features if raw audio is absent."""
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_dir = Path(cfg["paths"]["feature_cache_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])

    manifest_summary: Dict[str, Any] = {}
    raw_segments: Optional[List[Dict[str, Any]]] = None

    has_raw_audio = False
    if data_dir.exists():
        try:
            manifest = build_corpus_manifest(
                data_dir,
                supported_extensions=cfg["audio"]["supported_extensions"],
                probe_durations=True,
            )
            has_raw_audio = len(manifest) > 0
        except FileNotFoundError:
            manifest = []
    else:
        manifest = []

    if has_raw_audio:
        manifest_summary = summarize_manifest(manifest)
        save_manifest(manifest, results_dir / "metrics" / "corpus_manifest.json")
        segments, _lengths = segment_corpus(
            manifest,
            target_sr=cfg["audio"]["target_sr"],
            vad_top_db=cfg["segmentation"]["vad_top_db"],
            segment_duration=cfg["segmentation"]["segment_duration_sec"],
            overlap=cfg["segmentation"]["overlap"],
            min_tail_fraction=cfg["segmentation"]["min_tail_fraction"],
        )
        if not segments:
            raise DatasetUnavailableError(f"Audio files found in {data_dir}, but 0 segments survived VAD/segmentation.")
        features = np.vstack(
            [extract_acoustic_features(s["segment"], sr=s["sr"], n_mfcc=cfg["features"]["n_mfcc"]) for s in segments]
        ).astype(np.float32)
        metadata = [{k: v for k, v in s.items() if k != "segment"} for s in segments]
        raw_segments = segments
        return features, metadata, raw_segments, manifest_summary

    if require_audio_segments:
        raise DatasetUnavailableError(
            f"Raw audio files in '{data_dir}' are required for this experiment (e.g., noise/boundary/pretrained), "
            "but none were found."
        )

    features, metadata, _lengths = load_cached_features_with_manifest(cache_dir)
    if len(features) == 0:
        raise DatasetUnavailableError(
            f"Neither raw audio in '{data_dir}' nor cached features in '{cache_dir}' were found. "
            "Place dataset audio under data/fluent and data/stutter (or provide feature_cache/*.pkl) to run experiments."
        )

    manifest_summary = {
        "source": "feature_cache",
        "total_segments": len(metadata),
        "total_speakers": len({m["speaker_id"] for m in metadata}),
        "total_recordings": len({m["source_file"] for m in metadata}),
    }
    return features, metadata, None, manifest_summary


def load_optional_expert_annotations(cfg: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Load data/expert_annotations.csv if provided by qualified SLPs."""
    candidate = Path(cfg["paths"]["data_dir"]) / "expert_annotations.csv"
    if candidate.exists():
        return load_expert_annotations(candidate)
    return None


def run_single_split_pipeline(
    features: np.ndarray,
    metadata: Sequence[Dict[str, Any]],
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    cfg: Dict[str, Any],
    n_states: int = 6,
    scale_hmm: bool = True,
    feature_mode: str = "hybrid",
    seed: int = 42,
    expert_annotations: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Execute one leakage-free train/evaluate cycle on pre-validated speaker-independent indices."""
    set_global_seed(seed)
    verify_no_leakage(train_indices, test_indices, metadata)

    tr_ord, tr_lengths = compute_subset_lengths(metadata, train_indices)
    te_ord, te_lengths = compute_subset_lengths(metadata, test_indices)

    meta_tr = [metadata[i] for i in tr_ord]
    meta_te = [metadata[i] for i in te_ord]
    X_tr_raw = features[tr_ord]
    X_te_raw = features[te_ord]

    # 1. Fit HMM on training sequences ONLY
    hmm_wrapper = LeakageFreeGaussianHMM(
        n_components=n_states,
        covariance_type=cfg["hmm"]["covariance_type"],
        n_iter=cfg["hmm"]["n_iter"],
        tol=float(cfg["hmm"]["tol"]),
        random_state=seed,
        scale_features=scale_hmm,
    )
    hmm_wrapper.fit(X_tr_raw, lengths_train=tr_lengths)
    post_tr = hmm_wrapper.predict_posteriors(X_tr_raw, lengths=tr_lengths)
    post_te = hmm_wrapper.predict_posteriors(X_te_raw, lengths=te_lengths)
    test_ll = hmm_wrapper.score_sequences(X_te_raw, lengths=te_lengths)

    # 2. Fit heuristic pseudo-labeler on training stutter segments ONLY
    labeler = TrainOnlyHeuristicPseudoLabeler(
        margin_threshold=float(cfg["pseudo_labeling"].get("margin_abstention_threshold", 0.0))
    )
    y_tr_pseudo = labeler.fit_transform(X_tr_raw, meta_tr)
    y_te_pseudo = labeler.transform(X_te_raw, meta_te)

    # Filter out 'Ambiguous' segments if abstention threshold > 0
    tr_keep = [i for i, lbl in enumerate(y_tr_pseudo) if lbl != "Ambiguous"]
    te_keep = [i for i, lbl in enumerate(y_te_pseudo) if lbl != "Ambiguous"]

    X_tr_feat = build_feature_representation(X_tr_raw[tr_keep], post_tr[tr_keep], mode=feature_mode)
    X_te_feat = build_feature_representation(X_te_raw[te_keep], post_te[te_keep], mode=feature_mode)
    y_tr_final = [y_tr_pseudo[i] for i in tr_keep]
    y_te_final = [y_te_pseudo[i] for i in te_keep]
    meta_tr_kept = [meta_tr[i] for i in tr_keep]
    meta_te_kept = [meta_te[i] for i in te_keep]

    # 3. Train & evaluate SVM on speaker-grouped CV
    svm_res = train_and_evaluate_svm(
        X_train=X_tr_feat,
        y_train_labels=y_tr_final,
        train_speakers=[m["speaker_id"] for m in meta_tr_kept],
        X_test=X_te_feat,
        y_test_labels=y_te_final,
        param_grid=cfg["svm"]["param_grid"],
        cv_folds=int(cfg["svm"]["cv_folds"]),
        scoring=str(cfg["svm"]["scoring"]),
        seed=seed,
        feature_mode=feature_mode,
    )

    class_names = list(svm_res.label_encoder.classes_)
    metrics = compute_classification_metrics(
        svm_res.y_test_true,
        svm_res.y_test_pred,
        class_names=class_names,
        label_type="pseudo_label_agreement",
    )
    ci = speaker_bootstrap_confidence_intervals(
        svm_res.y_test_true,
        svm_res.y_test_pred,
        speaker_ids=[m["speaker_id"] for m in meta_te_kept],
        n_bootstrap=int(cfg["evaluation"]["bootstrap_iterations"]),
        confidence=float(cfg["evaluation"]["confidence_level"]),
        seed=seed,
    )
    calibration = compute_ece_and_brier(
        svm_res.y_test_true,
        svm_res.y_test_proba,
        n_bins=int(cfg["evaluation"]["ece_bins"]),
    )
    per_speaker = compute_subgroup_metrics(
        svm_res.y_test_true,
        svm_res.y_test_pred,
        [m["speaker_id"] for m in meta_te_kept],
    )
    per_condition = compute_subgroup_metrics(
        svm_res.y_test_true,
        svm_res.y_test_pred,
        [m.get("recording_condition", "unknown") for m in meta_te_kept],
    )

    expert_eval = None
    if expert_annotations:
        seg_ids_te = [m["segment_id"] for m in meta_te_kept]
        pred_names_te = list(svm_res.label_encoder.inverse_transform(svm_res.y_test_pred))
        try:
            expert_eval = {
                "pseudo_vs_expert": compare_pseudo_vs_expert_labels(
                    seg_ids_te, y_te_final, expert_annotations, class_names=STUTTER_CLASSES
                ),
                "model_vs_expert": compare_pseudo_vs_expert_labels(
                    seg_ids_te, pred_names_te, expert_annotations, class_names=STUTTER_CLASSES
                ),
            }
        except ValueError:
            expert_eval = None

    return {
        "feature_mode": feature_mode,
        "n_states": n_states,
        "scale_hmm": scale_hmm,
        "seed": seed,
        "n_train_segments": len(y_tr_final),
        "n_test_segments": len(y_te_final),
        "train_speakers": sorted({m["speaker_id"] for m in meta_tr_kept}),
        "test_speakers": sorted({m["speaker_id"] for m in meta_te_kept}),
        "hmm_diagnostics": {
            "converged": hmm_wrapper.diagnostics_.converged if hmm_wrapper.diagnostics_ else None,
            "n_iter_completed": hmm_wrapper.diagnostics_.n_iter_completed if hmm_wrapper.diagnostics_ else None,
            "train_ll": hmm_wrapper.diagnostics_.train_log_likelihood if hmm_wrapper.diagnostics_ else None,
            "test_ll": test_ll,
            "test_ll_per_frame": test_ll / max(1, len(X_te_raw)),
        },
        "svm_best_params": svm_res.best_params,
        "svm_cv_score": svm_res.best_cv_score,
        "metrics": metrics,
        "speaker_bootstrap_ci": ci,
        "calibration": calibration,
        "per_speaker": per_speaker,
        "per_condition": per_condition,
        "expert_eval": expert_eval,
        "_artifacts": {
            "hmm": hmm_wrapper,
            "labeler": labeler,
            "svm_result": svm_res,
            "X_te_feat": X_te_feat,
            "meta_te": meta_te_kept,
            "te_lengths": te_lengths,
        },
    }
