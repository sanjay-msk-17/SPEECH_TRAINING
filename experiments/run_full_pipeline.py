"""End-to-end speaker-independent training and evaluation runner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from experiments.common import (
    DatasetUnavailableError,
    load_corpus_features_and_metadata,
    load_optional_expert_annotations,
    run_single_split_pipeline,
)
from src.config import get_logger, load_config
from src.data.splits import create_speaker_independent_split, save_split_manifest
from src.evaluation.label_validation import export_annotation_template
from src.evaluation.reporting import (
    plot_confusion_matrix_figure,
    plot_reliability_diagram,
    save_csv_table,
    save_json_result,
)

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run speaker-independent Hybrid HMM-SVM evaluation.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["random_seed"])

    try:
        features, metadata, _raw_segments, manifest_summary = load_corpus_features_and_metadata(cfg)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result(
            {"status": "BLOCKED", "reason": str(exc)},
            results_dir / "metrics" / "experiment_status.json",
        )
        return 2

    split = create_speaker_independent_split(
        metadata,
        test_size=float(cfg["svm"]["test_size"]),
        seed=seed,
    )
    save_split_manifest(
        split,
        metadata,
        Path(cfg["paths"]["splits_dir"]) / f"speaker_split_seed_{seed}.json",
    )

    expert_ann = load_optional_expert_annotations(cfg)
    export_annotation_template(metadata, results_dir / "tables" / "slp_annotation_template.csv")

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
        expert_annotations=expert_ann,
    )
    artifacts = res.pop("_artifacts")
    res["manifest_summary"] = manifest_summary

    save_json_result(res, results_dir / "metrics" / "speaker_independent_hybrid_results.json")

    rows = [
        {"class": cls, **vals}
        for cls, vals in res["metrics"]["per_class"].items()
    ]
    save_csv_table(rows, results_dir / "tables" / "per_class_metrics.csv")

    plot_confusion_matrix_figure(
        res["metrics"]["confusion_matrix"],
        res["metrics"]["class_names"],
        results_dir / "figures" / "confusion_matrix_speaker_independent.png",
        title="Speaker-Independent Confusion Matrix (Pseudo-Label Agreement)",
    )
    plot_reliability_diagram(
        res["calibration"],
        results_dir / "figures" / "reliability_diagram.png",
    )
    logger.info(
        "Completed speaker-independent run: Acc=%.4f, Macro-F1=%.4f, Weighted-F1=%.4f, ECE=%.4f",
        res["metrics"]["accuracy"],
        res["metrics"]["macro_f1"],
        res["metrics"]["weighted_f1"],
        res["calibration"]["ece"],
    )
    _ = artifacts
    return 0


if __name__ == "__main__":
    sys.exit(main())
