"""Pseudo-label heuristic sensitivity and margin abstention experiments (R2.4)."""

from __future__ import annotations

import argparse
import copy
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from experiments.common import (
    DatasetUnavailableError,
    load_corpus_features_and_metadata,
    load_optional_expert_annotations,
)
from src.config import get_logger, load_config
from src.data.splits import create_speaker_independent_split
from src.evaluation.label_validation import compare_pseudo_vs_expert_labels
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.reporting import save_csv_table, save_json_result
from src.features.acoustic import compute_subset_lengths
from src.hmm.model import LeakageFreeGaussianHMM
from src.models.svm import build_feature_representation, train_and_evaluate_svm
from src.pseudo_labeling.heuristics import (
    DEFAULT_SUBTYPE_WEIGHTS,
    STUTTER_CLASSES,
    TrainOnlyHeuristicPseudoLabeler,
)

logger = get_logger(__name__)


def _scale_subtype_weight(
    base: Dict[str, Dict[str, float]],
    target_subtype: str,
    factor: float,
) -> Dict[str, Dict[str, float]]:
    w = copy.deepcopy(base)
    first_feat = next(iter(w[target_subtype]))
    w[target_subtype][first_feat] *= factor
    return w


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pseudo-label threshold & margin sensitivity experiments.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["random_seed"])

    try:
        features, metadata, _, _ = load_corpus_features_and_metadata(cfg)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result({"status": "BLOCKED", "reason": str(exc)}, results_dir / "metrics" / "sensitivity_status.json")
        return 2

    split = create_speaker_independent_split(metadata, test_size=float(cfg["svm"]["test_size"]), seed=seed)
    tr_ord, tr_lengths = compute_subset_lengths(metadata, split.train_indices)
    te_ord, te_lengths = compute_subset_lengths(metadata, split.test_indices)
    meta_tr = [metadata[i] for i in tr_ord]
    meta_te = [metadata[i] for i in te_ord]
    X_tr = features[tr_ord]
    X_te = features[te_ord]

    hmm = LeakageFreeGaussianHMM(n_components=int(cfg["hmm"]["n_states"]), random_state=seed)
    hmm.fit(X_tr, lengths_train=tr_lengths)
    post_tr = hmm.predict_posteriors(X_tr, lengths=tr_lengths)
    post_te = hmm.predict_posteriors(X_te, lengths=te_lengths)
    X_tr_hyb = build_feature_representation(X_tr, post_tr, mode="hybrid")
    X_te_hyb = build_feature_representation(X_te, post_te, mode="hybrid")

    baseline_labeler = TrainOnlyHeuristicPseudoLabeler().fit(X_tr, meta_tr)
    base_te_labels = baseline_labeler.transform(X_te, meta_te)
    expert_ann = load_optional_expert_annotations(cfg)

    variants = [("baseline_default", DEFAULT_SUBTYPE_WEIGHTS, 0.0)]
    for margin in [0.25, 0.5, 1.0]:
        variants.append((f"margin_abstain_{margin}", DEFAULT_SUBTYPE_WEIGHTS, margin))
    for subtype in DEFAULT_SUBTYPE_WEIGHTS:
        for factor in [0.5, 1.5]:
            variants.append((f"weight_{subtype.replace(' ', '_')}_{factor}x", _scale_subtype_weight(DEFAULT_SUBTYPE_WEIGHTS, subtype, factor), 0.0))

    rows: List[Dict[str, Any]] = []
    for name, weights, margin in variants:
        lbl = TrainOnlyHeuristicPseudoLabeler(subtype_weights=weights, margin_threshold=margin)
        y_tr = lbl.fit_transform(X_tr, meta_tr)
        y_te = lbl.transform(X_te, meta_te)

        tr_keep = [i for i, v in enumerate(y_tr) if v != "Ambiguous"]
        te_keep = [i for i, v in enumerate(y_te) if v != "Ambiguous"]

        comparable = [i for i in te_keep]
        flip_rate = float(
            np.mean([y_te[i] != base_te_labels[i] for i in comparable])
        ) if comparable else 0.0
        abstain_rate = float(1.0 - len(te_keep) / max(1, len(y_te)))

        svm_res = train_and_evaluate_svm(
            X_tr_hyb[tr_keep],
            [y_tr[i] for i in tr_keep],
            [meta_tr[i]["speaker_id"] for i in tr_keep],
            X_te_hyb[te_keep],
            [y_te[i] for i in te_keep],
            param_grid=cfg["svm"]["param_grid"],
            cv_folds=int(cfg["svm"]["cv_folds"]),
            scoring=str(cfg["svm"]["scoring"]),
            seed=seed,
        )
        m = compute_classification_metrics(svm_res.y_test_true, svm_res.y_test_pred, list(svm_res.label_encoder.classes_))

        noise_rate = None
        if expert_ann:
            try:
                comp = compare_pseudo_vs_expert_labels(
                    [meta_te[i]["segment_id"] for i in te_keep],
                    [y_te[i] for i in te_keep],
                    expert_ann,
                    class_names=STUTTER_CLASSES,
                )
                noise_rate = round(comp["label_noise_rate"], 4)
            except ValueError:
                noise_rate = None

        rows.append(
            {
                "variant": name,
                "abstain_rate": round(abstain_rate, 4),
                "flip_rate_vs_baseline": round(flip_rate, 4),
                "downstream_macro_f1": round(m["macro_f1"], 4),
                "downstream_accuracy": round(m["accuracy"], 4),
                "slp_label_noise_rate": noise_rate if noise_rate is not None else "NO_SLP_ANNOTATIONS",
                "class_counts": dict(Counter(y_te)),
            }
        )

    save_csv_table(rows, results_dir / "tables" / "pseudolabel_sensitivity.csv")
    save_json_result({"variants": rows}, results_dir / "metrics" / "pseudolabel_sensitivity.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
