"""Shared constants, ViHOS character/BIO metrics, and JSON helpers (stdlib-only)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

BIO_LABELS: list[str] = ["O", "B-T", "I-T"]
LABEL2ID: dict[str, int] = {"O": 0, "B-T": 1, "I-T": 2}
ID2LABEL: dict[int, str] = {0: "O", 1: "B-T", 2: "I-T"}

PAPER_EACL2023_TABLE3: list[dict[str, Any]] = [
    {
        "level": "Syllable",
        "model": "BiLSTM-CRF + Pho2W_syllable",
        "single_p": 0.4222,
        "single_r": 0.5009,
        "single_f1": 0.4329,
        "multi_p": 0.5134,
        "multi_r": 0.5712,
        "multi_f1": 0.5068,
        "all_p": 0.7452,
        "all_r": 0.7769,
        "all_f1": 0.7453,
    },
    {
        "level": "Syllable",
        "model": "XLM-R_Base",
        "single_p": 0.7604,
        "single_r": 0.7653,
        "single_f1": 0.7203,
        "multi_p": 0.7927,
        "multi_r": 0.7574,
        "multi_f1": 0.7327,
        "all_p": 0.7766,
        "all_r": 0.7574,
        "all_f1": 0.7467,
    },
    {
        "level": "Syllable",
        "model": "XLM-R_Large",
        "single_p": 0.7577,
        "single_r": 0.7679,
        "single_f1": 0.7214,
        "multi_p": 0.7829,
        "multi_r": 0.7569,
        "multi_f1": 0.7357,
        "all_p": 0.8071,
        "all_r": 0.7887,
        "all_f1": 0.7770,
    },
    {
        "level": "Word",
        "model": "BiLSTM-CRF + Pho2W_word",
        "single_p": 0.3196,
        "single_r": 0.4468,
        "single_f1": 0.3594,
        "multi_p": 0.3533,
        "multi_r": 0.5001,
        "multi_f1": 0.4013,
        "all_p": 0.6823,
        "all_r": 0.7489,
        "all_f1": 0.7036,
    },
    {
        "level": "Word",
        "model": "PhoBERT_Base",
        "single_p": 0.7392,
        "single_r": 0.7485,
        "single_f1": 0.7016,
        "multi_p": 0.7761,
        "multi_r": 0.7329,
        "multi_f1": 0.7092,
        "all_p": 0.7870,
        "all_r": 0.7680,
        "all_f1": 0.7569,
    },
    {
        "level": "Word",
        "model": "PhoBERT_Large",
        "single_p": 0.7435,
        "single_r": 0.7567,
        "single_f1": 0.7067,
        "multi_p": 0.7878,
        "multi_r": 0.7557,
        "multi_f1": 0.7321,
        "all_p": 0.8028,
        "all_r": 0.7835,
        "all_f1": 0.7716,
    },
]


def count_contiguous_ranges(indices: Iterable[int]) -> int:
    """Count the number of contiguous character-offset spans."""
    sorted_idx = sorted(set(indices))
    if not sorted_idx:
        return 0
    ranges = 1
    for i in range(1, len(sorted_idx)):
        if sorted_idx[i] != sorted_idx[i - 1] + 1:
            ranges += 1
    return ranges


def char_prf1(pred_offsets: Iterable[int], gold_offsets: Iterable[int]) -> tuple[float, float, float]:
    """Compute character-level Precision, Recall, and F1 for one sample."""
    pred_set = set(pred_offsets)
    gold_set = set(gold_offsets)
    if len(gold_set) == 0 and len(pred_set) == 0:
        return 1.0, 1.0, 1.0
    if len(gold_set) == 0 or len(pred_set) == 0:
        return 0.0, 0.0, 0.0
    inter = len(pred_set.intersection(gold_set))
    p = inter / len(pred_set)
    r = inter / len(gold_set)
    f1 = (2.0 * inter) / (len(pred_set) + len(gold_set))
    return p, r, f1


def evaluate_vihos(
    pred_char_lists: Sequence[Iterable[int]],
    gold_char_lists: Sequence[Iterable[int]],
) -> dict[str, dict[str, float | int]]:
    """Compute ViHOS official macro-averaged character P/R/F1 across span buckets."""
    buckets: dict[str, list[tuple[float, float, float]]] = {
        "single": [],
        "multi": [],
        "span_only": [],
        "clean": [],
        "all": [],
    }
    for pred_c, gold_c in zip(pred_char_lists, gold_char_lists):
        gold_list = list(gold_c)
        prf = char_prf1(pred_c, gold_list)
        buckets["all"].append(prf)
        n_ranges = count_contiguous_ranges(gold_list)
        if n_ranges == 0:
            buckets["clean"].append(prf)
        elif n_ranges == 1:
            buckets["single"].append(prf)
            buckets["span_only"].append(prf)
        else:
            buckets["multi"].append(prf)
            buckets["span_only"].append(prf)

    results: dict[str, dict[str, float | int]] = {}
    for name, vals in buckets.items():
        if not vals:
            results[name] = {"count": 0, "P": 0.0, "R": 0.0, "F1": 0.0}
        else:
            n = len(vals)
            results[name] = {
                "count": n,
                "P": float(sum(v[0] for v in vals) / n),
                "R": float(sum(v[1] for v in vals) / n),
                "F1": float(sum(v[2] for v in vals) / n),
            }
    return results


def count_invalid_bio_transitions(pred_bio_sequences: Sequence[Sequence[str]]) -> int:
    """Count invalid BIO transitions where I-T appears at index 0 or immediately after O."""
    invalid = 0
    for seq in pred_bio_sequences:
        prev_tag = "O"
        for tag in seq:
            if tag == "I-T" and prev_tag == "O":
                invalid += 1
            prev_tag = tag
    return invalid


def compute_bio_metrics(
    gold_bio_sequences: Sequence[Sequence[str]],
    pred_bio_sequences: Sequence[Sequence[str]],
) -> dict[str, Any]:
    """Compute token-level accuracy, macro-F1, per-tag P/R/F1/support, and 3x3 BIO confusion matrix."""
    if len(gold_bio_sequences) != len(pred_bio_sequences):
        raise ValueError(
            f"Sequence count mismatch: gold={len(gold_bio_sequences)}, pred={len(pred_bio_sequences)}"
        )

    tag_to_idx = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
    matrix = [[0 for _ in BIO_LABELS] for _ in BIO_LABELS]
    total_tokens = 0
    correct_tokens = 0

    for gold_seq, pred_seq in zip(gold_bio_sequences, pred_bio_sequences):
        if len(gold_seq) != len(pred_seq):
            raise ValueError(
                f"Token length mismatch in sentence: gold={len(gold_seq)}, pred={len(pred_seq)}"
            )
        for g_tag, p_tag in zip(gold_seq, pred_seq):
            if g_tag not in tag_to_idx:
                raise ValueError(f"Unknown gold BIO tag: {g_tag!r}")
            if p_tag not in tag_to_idx:
                raise ValueError(f"Unknown predicted BIO tag: {p_tag!r}")
            gi = tag_to_idx[g_tag]
            pi = tag_to_idx[p_tag]
            matrix[gi][pi] += 1
            total_tokens += 1
            if gi == pi:
                correct_tokens += 1

    per_tag: dict[str, dict[str, float | int]] = {}
    f1_sum = 0.0
    for idx, lbl in enumerate(BIO_LABELS):
        tp = matrix[idx][idx]
        support = sum(matrix[idx])
        pred_total = sum(matrix[r][idx] for r in range(len(BIO_LABELS)))
        precision = (tp / pred_total) if pred_total > 0 else 0.0
        recall = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_tag[lbl] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(support),
        }
        f1_sum += f1

    accuracy = (correct_tokens / total_tokens) if total_tokens > 0 else 0.0
    macro_f1 = f1_sum / len(BIO_LABELS)
    return {
        "total_tokens": int(total_tokens),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "invalid_bio_transitions": count_invalid_bio_transitions(pred_bio_sequences),
        "per_tag": per_tag,
        "confusion_matrix": {
            "labels": list(BIO_LABELS),
            "matrix": matrix,
        },
    }


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON file with UTF-8 encoding."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_optional_json(path: str | Path | None) -> dict[str, Any] | None:
    """Load a JSON file if path is provided and exists, else return None."""
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        return None
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str | Path) -> Path:
    """Save JSON data with UTF-8 encoding, creating parent directories if needed."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out
