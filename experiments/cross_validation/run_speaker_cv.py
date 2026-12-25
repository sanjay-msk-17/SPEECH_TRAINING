"""Multi-seed speaker-grouped cross-validation and subgroup breakdown (R2.2)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from experiments.common import (
    DatasetUnavailableError,
    load_corpus_features_and_metadata,
    load_optional_expert_annotations,
    run_single_split_pipeline,
)
from src.config import get_logger, load_config
from src.data.splits import create_speaker_cv_folds
from src.evaluation.reporting import save_csv_table, save_json_result

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run multi-seed speaker-grouped CV.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])

    try:
        features, metadata, _, _ = load_corpus_features_and_metadata(cfg)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result({"status": "BLOCKED", "reason": str(exc)}, results_dir / "metrics" / "speaker_cv_status.json")
        return 2

    expert_ann = load_optional_expert_annotations(cfg)
    fold_rows: List[Dict[str, Any]] = []
    speaker_rows: List[Dict[str, Any]] = []
    condition_rows: List[Dict[str, Any]] = []

    for seed in cfg["evaluation"]["seeds"]:
        folds = create_speaker_cv_folds(metadata, n_splits=int(cfg["svm"]["cv_folds"]), seed=int(seed))
        for fold_idx, (tr_idx, te_idx) in enumerate(folds):
            res = run_single_split_pipeline(
                features=features,
                metadata=metadata,
                train_indices=tr_idx,
                test_indices=te_idx,
                cfg=cfg,
                n_states=int(cfg["hmm"]["n_states"]),
                scale_hmm=bool(cfg["hmm"]["scale_features"]),
                feature_mode="hybrid",
                seed=int(seed),
                expert_annotations=expert_ann,
            )
            res.pop("_artifacts", None)
            m = res["metrics"]
            fold_rows.append(
                {
                    "seed": int(seed),
                    "fold": fold_idx,
                    "n_test": res["n_test_segments"],
                    "accuracy": round(m["accuracy"], 4),
                    "macro_f1": round(m["macro_f1"], 4),
                    "weighted_f1": round(m["weighted_f1"], 4),
                    "ece": round(res["calibration"]["ece"], 4),
                }
            )
            for spk, vals in res["per_speaker"].items():
                speaker_rows.append({"seed": int(seed), "fold": fold_idx, "speaker_id": spk, **vals})
            for cond, vals in res["per_condition"].items():
                condition_rows.append({"seed": int(seed), "fold": fold_idx, "condition": cond, **vals})

    summary = {
        "n_runs": len(fold_rows),
        "accuracy_mean": float(np.mean([r["accuracy"] for r in fold_rows])),
        "accuracy_std": float(np.std([r["accuracy"] for r in fold_rows])),
        "macro_f1_mean": float(np.mean([r["macro_f1"] for r in fold_rows])),
        "macro_f1_std": float(np.std([r["macro_f1"] for r in fold_rows])),
        "weighted_f1_mean": float(np.mean([r["weighted_f1"] for r in fold_rows])),
        "weighted_f1_std": float(np.std([r["weighted_f1"] for r in fold_rows])),
    }

    save_csv_table(fold_rows, results_dir / "tables" / "speaker_cv_folds.csv")
    save_csv_table(speaker_rows, results_dir / "tables" / "per_speaker_performance.csv")
    save_csv_table(condition_rows, results_dir / "tables" / "per_condition_performance.csv")
    save_json_result(summary, results_dir / "metrics" / "speaker_cv_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
