"""Controlled baseline comparisons on identical speaker-independent splits (R2.3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

from experiments.common import (
    DatasetUnavailableError,
    load_corpus_features_and_metadata,
    load_optional_expert_annotations,
    run_single_split_pipeline,
)
from src.config import get_logger, load_config
from src.data.splits import create_speaker_independent_split
from src.evaluation.calibration import compute_ece_and_brier
from src.evaluation.metrics import compute_classification_metrics, speaker_bootstrap_confidence_intervals
from src.evaluation.reporting import save_csv_table, save_json_result
from src.features.acoustic import compute_subset_lengths
from src.features.pretrained import extract_pretrained_embeddings
from src.models.svm import train_and_evaluate_svm
from src.pseudo_labeling.heuristics import TrainOnlyHeuristicPseudoLabeler

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run baseline model comparisons on identical speaker splits.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--pretrained-model", type=str, default="facebook/wav2vec2-base")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["random_seed"])

    try:
        features, metadata, raw_segments, _ = load_corpus_features_and_metadata(cfg)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result({"status": "BLOCKED", "reason": str(exc)}, results_dir / "metrics" / "baselines_status.json")
        return 2

    split = create_speaker_independent_split(metadata, test_size=float(cfg["svm"]["test_size"]), seed=seed)
    expert_ann = load_optional_expert_annotations(cfg)

    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}

    for name, mode in [
        ("Acoustic-Only SVM (53-D)", "acoustic"),
        ("HMM-Posterior SVM (6-D)", "hmm_only"),
        ("Hybrid HMM-SVM (59-D)", "hybrid"),
    ]:
        res = run_single_split_pipeline(
            features=features,
            metadata=metadata,
            train_indices=split.train_indices,
            test_indices=split.test_indices,
            cfg=cfg,
            n_states=int(cfg["hmm"]["n_states"]),
            scale_hmm=bool(cfg["hmm"]["scale_features"]),
            feature_mode=mode,
            seed=seed,
            expert_annotations=expert_ann,
        )
        res.pop("_artifacts", None)
        details[name] = res
        rows.append(
            {
                "baseline": name,
                "status": "COMPLETED",
                "accuracy": round(res["metrics"]["accuracy"], 4),
                "macro_f1": round(res["metrics"]["macro_f1"], 4),
                "weighted_f1": round(res["metrics"]["weighted_f1"], 4),
                "ece": round(res["calibration"]["ece"], 4),
            }
        )

    # Pretrained speech representation baseline (requires raw audio + local/cached HuggingFace weights)
    if raw_segments is None:
        details["Pretrained Speech Embedding + SVM"] = {
            "status": "SKIPPED",
            "reason": "Raw audio segments unavailable (running from cached 53-D features only).",
        }
        rows.append({"baseline": f"Pretrained ({args.pretrained_model}) + SVM", "status": "SKIPPED_NO_RAW_AUDIO"})
    else:
        tr_ord, _ = compute_subset_lengths(metadata, split.train_indices)
        te_ord, _ = compute_subset_lengths(metadata, split.test_indices)
        tr_audio = [raw_segments[i]["segment"] for i in tr_ord]
        te_audio = [raw_segments[i]["segment"] for i in te_ord]
        emb_tr, err_tr = extract_pretrained_embeddings(tr_audio, sr=cfg["audio"]["target_sr"], model_name=args.pretrained_model)
        emb_te, err_te = (None, err_tr) if emb_tr is None else extract_pretrained_embeddings(
            te_audio, sr=cfg["audio"]["target_sr"], model_name=args.pretrained_model
        )
        if emb_tr is None or emb_te is None:
            reason = err_tr or err_te or "Unknown pretrained extraction error"
            details["Pretrained Speech Embedding + SVM"] = {"status": "SKIPPED", "reason": reason}
            rows.append({"baseline": f"Pretrained ({args.pretrained_model}) + SVM", "status": f"SKIPPED: {reason}"})
        else:
            labeler = TrainOnlyHeuristicPseudoLabeler()
            meta_tr = [metadata[i] for i in tr_ord]
            meta_te = [metadata[i] for i in te_ord]
            y_tr = labeler.fit_transform(features[tr_ord], meta_tr)
            y_te = labeler.transform(features[te_ord], meta_te)
            svm_res = train_and_evaluate_svm(
                X_train=emb_tr,
                y_train_labels=y_tr,
                train_speakers=[m["speaker_id"] for m in meta_tr],
                X_test=emb_te,
                y_test_labels=y_te,
                param_grid=cfg["svm"]["param_grid"],
                cv_folds=int(cfg["svm"]["cv_folds"]),
                scoring=str(cfg["svm"]["scoring"]),
                seed=seed,
                feature_mode="pretrained",
            )
            m = compute_classification_metrics(svm_res.y_test_true, svm_res.y_test_pred, list(svm_res.label_encoder.classes_))
            cal = compute_ece_and_brier(svm_res.y_test_true, svm_res.y_test_proba)
            ci = speaker_bootstrap_confidence_intervals(
                svm_res.y_test_true, svm_res.y_test_pred, [m_["speaker_id"] for m_ in meta_te], seed=seed
            )
            details["Pretrained Speech Embedding + SVM"] = {"status": "COMPLETED", "metrics": m, "calibration": cal, "ci": ci}
            rows.append(
                {
                    "baseline": f"Pretrained ({args.pretrained_model}) + SVM",
                    "status": "COMPLETED",
                    "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "weighted_f1": round(m["weighted_f1"], 4),
                    "ece": round(cal["ece"], 4),
                }
            )

    save_csv_table(rows, results_dir / "tables" / "baseline_comparison.csv")
    save_json_result(details, results_dir / "metrics" / "baseline_comparison.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
