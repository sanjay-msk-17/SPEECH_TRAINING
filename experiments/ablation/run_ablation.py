"""Controlled ablation experiments (R2.1): feature modes, HMM state counts, and HMM scaling."""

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
from src.evaluation.reporting import save_csv_table, save_json_result

logger = get_logger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run controlled ablation studies on identical speaker splits.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    results_dir = Path(cfg["paths"]["results_dir"])
    seed = int(cfg["project"]["random_seed"])

    try:
        features, metadata, _, _ = load_corpus_features_and_metadata(cfg)
    except DatasetUnavailableError as exc:
        logger.error(str(exc))
        save_json_result({"status": "BLOCKED", "reason": str(exc)}, results_dir / "metrics" / "ablation_status.json")
        return 2

    split = create_speaker_independent_split(metadata, test_size=float(cfg["svm"]["test_size"]), seed=seed)
    expert_ann = load_optional_expert_annotations(cfg)

    configs_to_run = [
        ("acoustic_only", "acoustic", 6, True),
        ("hmm_posteriors_k6", "hmm_only", 6, True),
        ("hybrid_k6_unscaled_hmm", "hybrid", 6, False),
    ]
    for k in cfg["hmm"]["ablation_state_counts"]:
        configs_to_run.append((f"hybrid_k{k}_scaled_hmm", "hybrid", int(k), True))

    summary_rows: List[Dict[str, Any]] = []
    full_records: Dict[str, Any] = {}

    for label, mode, k_states, scale_hmm in configs_to_run:
        res = run_single_split_pipeline(
            features=features,
            metadata=metadata,
            train_indices=split.train_indices,
            test_indices=split.test_indices,
            cfg=cfg,
            n_states=k_states,
            scale_hmm=scale_hmm,
            feature_mode=mode,
            seed=seed,
            expert_annotations=expert_ann,
        )
        res.pop("_artifacts", None)
        full_records[label] = res
        m = res["metrics"]
        ci = res["speaker_bootstrap_ci"]
        summary_rows.append(
            {
                "experiment": label,
                "feature_mode": mode,
                "hmm_states": k_states,
                "scale_hmm": scale_hmm,
                "accuracy": round(m["accuracy"], 4),
                "macro_f1": round(m["macro_f1"], 4),
                "macro_f1_ci_low": round(ci["macro_f1"]["ci_low"], 4),
                "macro_f1_ci_high": round(ci["macro_f1"]["ci_high"], 4),
                "weighted_f1": round(m["weighted_f1"], 4),
                "ece": round(res["calibration"]["ece"], 4),
                "test_ll_per_frame": round(res["hmm_diagnostics"]["test_ll_per_frame"], 4),
            }
        )

    save_csv_table(summary_rows, results_dir / "tables" / "ablation_results.csv")
    save_json_result(full_records, results_dir / "metrics" / "ablation_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
