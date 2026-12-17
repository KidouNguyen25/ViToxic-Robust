"""Evaluation helpers bridging ViSoBERT outputs with ViToxic-Robust's strict evaluator.

Always delegates official metric validation to
`vitoxic_robust.evaluation.metrics.evaluate` and appends Weighted F1 (WF1) for
comparison against Nguyen et al. (EMNLP 2023, Table 4) without mixing literature
scores and experimental group results.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Sequence

from vitoxic_robust.data.schema import LABELS
from vitoxic_robust.evaluation.metrics import evaluate as vitoxic_evaluate


LITERATURE_VISOBERT_VIHSD_TABLE4: dict[str, Any] = {
    "tag": "LITERATURE",
    "source": "Nguyen et al. (2023), EMNLP 2023, Table 4 (UIT-ViHSD, raw text)",
    "framework": "simpletransformers==0.63.11",
    "hyperparameters_reported": {
        "optimizer": "AdamW",
        "learning_rate": 2e-5,
        "adam_epsilon": 1e-8,
        "batch_size": 40,
        "max_seq_length": 128,
        "epochs": 10,
        "random_seed": None,
    },
    "accuracy": 0.8851,
    "weighted_f1": 0.8831,
    "macro_f1": 0.6877,
    "notes": (
        "Literature reference only (never mix with group results). "
        "Paper does not publish random seed; Table 7 prints 68.74% MF1 for the "
        "raw-text reference row (0.03% typographical difference)."
    ),
}


def compute_weighted_f1(per_class: dict[str, dict[str, float | int]], total_support: int) -> float:
    """Compute support-weighted F1 from per-class metric dictionaries."""
    if total_support <= 0:
        return 0.0
    weighted_sum = sum(
        float(per_class[label]["f1"]) * int(per_class[label]["support"])
        for label in LABELS
    )
    return weighted_sum / total_support


def compute_in_memory_metrics(
    gold_ids: Sequence[int],
    pred_ids: Sequence[int],
) -> dict[str, Any]:
    """Compute Macro-F1, Weighted-F1, Accuracy, HATE recall, and confusion matrix."""
    if len(gold_ids) != len(pred_ids):
        raise ValueError(
            f"Length mismatch: gold_ids ({len(gold_ids)}) != pred_ids ({len(pred_ids)})"
        )
    total = len(gold_ids)
    if total == 0:
        raise ValueError("Cannot compute metrics on an empty sequence.")

    num_labels = len(LABELS)
    matrix = [[0 for _ in range(num_labels)] for _ in range(num_labels)]
    for g, p in zip(gold_ids, pred_ids):
        matrix[int(g)][int(p)] += 1

    per_class: dict[str, dict[str, float | int]] = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(matrix[j][i] for j in range(num_labels))
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    macro_f1 = sum(float(row["f1"]) for row in per_class.values()) / num_labels
    weighted_f1 = compute_weighted_f1(per_class, total)
    accuracy = sum(matrix[i][i] for i in range(num_labels)) / total
    return {
        "support": total,
        "labels": list(LABELS),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "hate_recall": float(per_class["HATE"]["recall"]),
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "per_class": per_class,
    }


def evaluate_predictions_with_vitoxic(
    predictions_csv: str | Path,
    reference_csv: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Validate and score a prediction CSV using ViToxic-Robust's official evaluator.

    Writes:
      - metrics.json (exact ViToxic-Robust CLI schema)
      - metrics.csv  (exact ViToxic-Robust CLI schema)
      - metrics_extended.json (adds weighted_f1 for EMNLP 2023 Table 4 comparison)
    """
    official_metrics = vitoxic_evaluate(predictions_csv, reference_csv)
    weighted_f1 = compute_weighted_f1(
        official_metrics["per_class"], int(official_metrics["support"])
    )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(
        json.dumps(official_metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["label", "precision", "recall", "f1", "support"]
        )
        writer.writeheader()
        for label in LABELS:
            writer.writerow({"label": label, **official_metrics["per_class"][label]})

    extended = {**official_metrics, "weighted_f1": weighted_f1}
    (out_dir / "metrics_extended.json").write_text(
        json.dumps(extended, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return extended


def build_paper_comparison(
    test_metrics: dict[str, Any],
    *,
    is_smoke_test: bool,
) -> dict[str, Any]:
    """Compare test scores against literature while preserving strict separation."""
    lit = LITERATURE_VISOBERT_VIHSD_TABLE4
    result_type = "SMOKE_TEST_NOT_BENCHMARK" if is_smoke_test else "GROUP_RESULT"
    return {
        "result_type": result_type,
        "group_test_metrics": {
            "accuracy": round(float(test_metrics["accuracy"]), 6),
            "weighted_f1": round(float(test_metrics["weighted_f1"]), 6),
            "macro_f1": round(float(test_metrics["macro_f1"]), 6),
            "hate_recall": round(float(test_metrics["hate_recall"]), 6),
            "support": int(test_metrics["support"]),
        },
        "literature_reference": lit,
        "delta_vs_literature_percentage_points": None
        if is_smoke_test
        else {
            "accuracy_pp": round((float(test_metrics["accuracy"]) - lit["accuracy"]) * 100.0, 2),
            "weighted_f1_pp": round(
                (float(test_metrics["weighted_f1"]) - lit["weighted_f1"]) * 100.0, 2
            ),
            "macro_f1_pp": round((float(test_metrics["macro_f1"]) - lit["macro_f1"]) * 100.0, 2),
        },
    }
