"""Publication-quality table and figure exporters."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def save_json_result(payload: Dict[str, Any], filepath: str | os.PathLike[str]) -> None:
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_csv_table(rows: Sequence[Dict[str, Any]], filepath: str | os.PathLike[str]) -> None:
    out = Path(filepath)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_confusion_matrix_figure(
    cm: np.ndarray | List[List[int]],
    class_names: Sequence[str],
    output_path: str | os.PathLike[str],
    title: str = "Speaker-Independent Confusion Matrix",
    normalize: bool = True,
) -> None:
    """Save raw + row-normalized confusion matrix heatmap."""
    cm_arr = np.asarray(cm, dtype=np.int64)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 7.5))
    if normalize:
        row_sums = cm_arr.sum(axis=1, keepdims=True)
        norm_cm = np.divide(cm_arr, np.where(row_sums == 0, 1, row_sums), dtype=np.float64)
        annot = np.empty_like(cm_arr, dtype=object)
        for i in range(cm_arr.shape[0]):
            for j in range(cm_arr.shape[1]):
                annot[i, j] = f"{cm_arr[i, j]}\n({norm_cm[i, j]*100:.1f}%)"
        sns.heatmap(
            norm_cm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0.0,
            vmax=1.0,
            ax=ax,
            square=True,
        )
    else:
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            square=True,
        )

    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("Reference Label", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    calibration_dict: Dict[str, Any],
    output_path: str | os.PathLike[str],
    title: str = "Probability Calibration Reliability Diagram",
) -> None:
    """Plot reliability diagram from compute_ece_and_brier() output."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bins = calibration_dict["bins"]
    confs = [b["mean_confidence"] for b in bins if b["count"] > 0]
    accs = [b["mean_accuracy"] for b in bins if b["count"] > 0]

    fig, ax = plt.subplots(figsize=(6.5, 6.0))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    if confs:
        ax.plot(confs, accs, "o-", linewidth=2, color="#1f77b4", label=f"Model (ECE={calibration_dict['ece']:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean Predicted Confidence", fontweight="bold")
    ax.set_ylabel("Empirical Accuracy", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
