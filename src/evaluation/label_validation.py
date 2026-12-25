"""Expert SLP annotation validation: agreement, precision, recall, F1, and Cohen's kappa."""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def load_expert_annotations(csv_path: str | os.PathLike[str]) -> Dict[str, str]:
    """Load SLP segment-level annotations from CSV (columns: segment_id, expert_label)."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Expert annotation file not found: {path}")

    annotations: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seg_id = (row.get("segment_id") or "").strip()
            label = (row.get("expert_label") or "").strip()
            if seg_id and label:
                annotations[seg_id] = label
    return annotations


def compare_pseudo_vs_expert_labels(
    segment_ids: Sequence[str],
    pseudo_labels: Sequence[str],
    expert_annotations: Dict[str, str],
    class_names: Sequence[str] | None = None,
) -> Dict[str, Any]:
    """Compute agreement, per-class P/R/F1, and Cohen's kappa against expert labels."""
    y_expert: List[str] = []
    y_pseudo: List[str] = []
    matched_ids: List[str] = []

    for seg_id, p_label in zip(segment_ids, pseudo_labels):
        if seg_id in expert_annotations:
            matched_ids.append(seg_id)
            y_expert.append(expert_annotations[seg_id])
            y_pseudo.append(p_label)

    if not matched_ids:
        raise ValueError("No overlapping segment_ids found between pseudo-labels and expert annotations.")

    labels = list(class_names) if class_names else sorted(set(y_expert) | set(y_pseudo))
    acc = float(accuracy_score(y_expert, y_pseudo))
    kappa = float(cohen_kappa_score(y_expert, y_pseudo, labels=labels))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_expert, y_pseudo, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_expert, y_pseudo, labels=labels)

    per_class = {
        cls: {
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
            "support": int(sup[i]),
        }
        for i, cls in enumerate(labels)
    }

    return {
        "n_annotated_segments": len(matched_ids),
        "overall_agreement": acc,
        "cohens_kappa": kappa,
        "macro_f1": float(np.mean(f1)),
        "label_noise_rate": float(1.0 - acc),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "labels": labels,
    }


def export_annotation_template(
    metadata_list: Sequence[Dict[str, Any]],
    output_csv: str | os.PathLike[str],
    max_per_speaker: int | None = None,
) -> Path:
    """Create a blind SLP annotation spreadsheet (omitting pseudo-labels to avoid anchoring bias)."""
    out = Path(output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    per_spk: Dict[str, int] = {}

    fieldnames = [
        "segment_id",
        "source_file",
        "speaker_id",
        "start_sec",
        "end_sec",
        "recording_condition",
        "expert_label",
        "confidence_1_to_5",
        "secondary_label_if_mixed",
        "annotator_id",
        "notes",
    ]
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for meta in metadata_list:
            spk = str(meta.get("speaker_id", "unknown"))
            count = per_spk.get(spk, 0)
            if max_per_speaker is not None and count >= max_per_speaker:
                continue
            per_spk[spk] = count + 1
            writer.writerow(
                {
                    "segment_id": meta["segment_id"],
                    "source_file": meta["source_file"],
                    "speaker_id": spk,
                    "start_sec": meta.get("start_sec", ""),
                    "end_sec": meta.get("end_sec", ""),
                    "recording_condition": meta.get("recording_condition", "unknown"),
                    "expert_label": "",
                    "confidence_1_to_5": "",
                    "secondary_label_if_mixed": "",
                    "annotator_id": "",
                    "notes": "",
                }
            )
    return out
