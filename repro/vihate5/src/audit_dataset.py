"""Audit ViHSD dataset splits, label balance, duplicates/leakage, and token lengths."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from src.common import (
    LABEL_ID_TO_NAME,
    format_input_text,
    get_environment_info,
    load_config,
    load_vihsd_splits,
    save_json,
)
from transformers import AutoTokenizer


def _norm_text(text: str | None) -> str:
    return " ".join((text or "").strip().lower().split())


def audit_vihsd(cfg: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    """Run comprehensive ViHSD dataset audit and token length profiling."""
    dataset = load_vihsd_splits(cfg)
    ds_cfg = cfg["dataset"]
    text_col = ds_cfg["text_column"]
    label_col = ds_cfg["label_column"]
    prefix = ds_cfg["task_prefix"]

    local_base = Path(cfg["models"].get("pretrained_base_local", "models/ViHateT5-base-pt"))
    tok_source = str(local_base) if local_base.exists() else cfg["models"]["pretrained_base"]
    tokenizer = AutoTokenizer.from_pretrained(tok_source)

    split_stats: dict[str, Any] = {}
    split_norm_sets: dict[str, set[str]] = {}
    split_norm_label_maps: dict[str, dict[str, set[int]]] = {}

    for split_name in ["train", "validation", "test"]:
        ds = dataset[split_name]
        texts = ds[text_col]
        labels = ds[label_col]

        null_count = sum(1 for t in texts if t is None or str(t).strip() == "")
        label_counts = Counter(int(lbl) for lbl in labels)
        label_dist = {
            LABEL_ID_TO_NAME[k]: {
                "count": int(label_counts.get(k, 0)),
                "ratio": round(label_counts.get(k, 0) / len(ds), 4),
            }
            for k in sorted(LABEL_ID_TO_NAME.keys())
        }

        norm_texts = [_norm_text(t) for t in texts]
        unique_norm = set(norm_texts)
        norm_to_labels: dict[str, set[int]] = {}
        for nt, lbl in zip(norm_texts, labels):
            norm_to_labels.setdefault(nt, set()).add(int(lbl))

        conflicting_intra = sum(1 for s in norm_to_labels.values() if len(s) > 1)
        split_norm_sets[split_name] = unique_norm
        split_norm_label_maps[split_name] = norm_to_labels

        prefixed = [format_input_text(t, prefix) for t in texts]
        enc = tokenizer(prefixed, truncation=False, padding=False)
        lengths = np.array([len(ids) for ids in enc["input_ids"]], dtype=np.int32)

        split_stats[split_name] = {
            "num_rows": len(ds),
            "null_or_empty_text": null_count,
            "unique_normalized_texts": len(unique_norm),
            "intra_split_duplicates": len(ds) - len(unique_norm),
            "intra_split_conflicting_labels": conflicting_intra,
            "label_distribution": label_dist,
            "token_length": {
                "min": int(lengths.min()),
                "mean": round(float(lengths.mean()), 2),
                "p50": int(np.percentile(lengths, 50)),
                "p95": int(np.percentile(lengths, 95)),
                "p99": int(np.percentile(lengths, 99)),
                "max": int(lengths.max()),
                "pct_le_128": round(float((lengths <= 128).mean() * 100), 2),
                "pct_le_256": round(float((lengths <= 256).mean() * 100), 2),
            },
        }

    cross_overlap = {
        "train_validation_overlap": len(split_norm_sets["train"] & split_norm_sets["validation"]),
        "train_test_overlap": len(split_norm_sets["train"] & split_norm_sets["test"]),
        "validation_test_overlap": len(split_norm_sets["validation"] & split_norm_sets["test"]),
    }

    manifest = {
        "dataset_id": ds_cfg["hf_id"],
        "text_column": text_col,
        "label_column": label_col,
        "label_mapping": LABEL_ID_TO_NAME,
        "task_prefix": prefix,
        "tokenizer": cfg["models"]["pretrained_base"],
        "splits": split_stats,
        "cross_split_overlap_normalized": cross_overlap,
        "environment": get_environment_info(),
    }

    save_json(manifest, output_dir / "vihsd_manifest.json")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit ViHSD dataset and generate manifest.")
    parser.add_argument("--config", type=Path, default=Path("configs/vihsd_protocol.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    manifest = audit_vihsd(cfg, args.output_dir)
    print(f"Saved ViHSD manifest to {args.output_dir / 'vihsd_manifest.json'}")
    for split, info in manifest["splits"].items():
        print(
            f"[{split}] rows={info['num_rows']}, empty={info['null_or_empty_text']}, "
            f"dups={info['intra_split_duplicates']}, tok_p99={info['token_length']['p99']}, "
            f"<=256={info['token_length']['pct_le_256']}%"
        )
    print("Cross-split normalized overlaps:", manifest["cross_split_overlap_normalized"])


if __name__ == "__main__":
    main()
