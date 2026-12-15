"""Shared configuration, seeding, dataset loading, metrics, and GPU telemetry."""

from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

LABEL_NAMES: list[str] = ["CLEAN", "OFFENSIVE", "HATE"]
LABEL_ID_TO_NAME: dict[int, str] = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
LABEL_NAME_TO_ID: dict[str, int] = {name: idx for idx, name in LABEL_ID_TO_NAME.items()}


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix RNG seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_torch_dtype(precision: str) -> tuple[torch.dtype, str]:
    """Resolve requested precision string into torch.dtype and effective mode label."""
    req = precision.lower().strip()
    if not torch.cuda.is_available():
        return torch.float32, "fp32_cpu"
    if req == "bf16":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16, "bf16"
        return torch.float16, "fp16_fallback"
    if req == "fp16":
        return torch.float16, "fp16"
    return torch.float32, "fp32"


def load_vihsd_splits(cfg: dict[str, Any]) -> DatasetDict:
    """Load the official ViHSD dataset splits from local CSVs (if present) or Hugging Face Hub."""
    ds_cfg = cfg["dataset"]
    local_dir = Path(ds_cfg.get("local_dir", "data/vihsd"))
    if local_dir.exists():
        train_csv = local_dir / "train.csv"
        val_csv = local_dir / "dev.csv"
        if not val_csv.exists():
            val_csv = local_dir / "validation.csv"
        test_csv = local_dir / "test.csv"
        if train_csv.exists() and val_csv.exists() and test_csv.exists():
            text_col = ds_cfg["text_column"]
            label_col = ds_cfg["label_column"]

            def _read_split(csv_path: Path) -> Dataset:
                df = pd.read_csv(csv_path, keep_default_na=False, encoding="utf-8")
                df[text_col] = df[text_col].astype(str)
                df[label_col] = df[label_col].astype(int)
                return Dataset.from_pandas(df, preserve_index=False)

            dataset = DatasetDict(
                {
                    "train": _read_split(train_csv),
                    "validation": _read_split(val_csv),
                    "test": _read_split(test_csv),
                }
            )
            _validate_splits(dataset, ds_cfg.get("expected_splits", {}), str(local_dir))
            return dataset

    hf_id = ds_cfg["hf_id"]
    dataset = load_dataset(hf_id)
    _validate_splits(dataset, ds_cfg.get("expected_splits", {}), hf_id)
    return dataset


def _validate_splits(
    dataset: DatasetDict,
    expected_splits: dict[str, int],
    source_name: str,
) -> None:
    for split_name, expected_count in expected_splits.items():
        if split_name not in dataset:
            raise KeyError(f"Missing expected split '{split_name}' in {source_name}.")
        actual = len(dataset[split_name])
        if actual != expected_count:
            raise ValueError(
                f"Split '{split_name}' count mismatch in {source_name}: "
                f"expected {expected_count}, got {actual}."
            )


def format_input_text(text: str | None, task_prefix: str) -> str:
    """Format a raw comment into a ViHateT5 prefixed sequence."""
    safe_text = "" if text is None else str(text)
    return f"{task_prefix}{safe_text}"


def normalize_prediction(raw_text: str | None) -> tuple[str, bool, bool]:
    """Normalize generated text to CLEAN / OFFENSIVE / HATE.

    Returns:
        (mapped_label, is_valid_label, is_exact_match)
    """
    cleaned = (raw_text or "").strip().upper()
    if cleaned in LABEL_NAME_TO_ID:
        return cleaned, True, True

    matched = [lbl for lbl in LABEL_NAMES if lbl in cleaned]
    if len(matched) == 1:
        return matched[0], True, False

    # Fallback to majority class CLEAN so confusion matrix remains well-defined,
    # while explicitly flagging is_valid=False for audit reporting.
    return "CLEAN", False, False


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str],
) -> dict[str, Any]:
    """Compute Macro-F1 (primary metric), weighted F1, accuracy, per-class stats, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=LABEL_NAMES, average="macro", zero_division=0))
    weighted_f1 = float(
        f1_score(y_true, y_pred, labels=LABEL_NAMES, average="weighted", zero_division=0)
    )
    acc = float(accuracy_score(y_true, y_pred))

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=LABEL_NAMES,
        average=None,
        zero_division=0,
    )
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, label in enumerate(LABEL_NAMES):
        per_class[label] = {
            "precision": float(prec[idx]),
            "recall": float(rec[idx]),
            "f1": float(f1[idx]),
            "support": int(sup[idx]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=LABEL_NAMES).tolist()
    return {
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "accuracy": acc,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": LABEL_NAMES,
            "matrix": cm,
        },
    }


def reset_vram_stats() -> None:
    """Reset PyTorch CUDA peak memory statistics before a measured run."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> dict[str, float | None]:
    """Read real peak VRAM allocated and reserved via torch.cuda.max_memory_allocated."""
    if not torch.cuda.is_available():
        return {"peak_allocated_mb": None, "peak_reserved_mb": None}
    torch.cuda.synchronize()
    return {
        "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / (1024**2), 2),
    }


def get_environment_info() -> dict[str, Any]:
    """Collect runtime hardware and library versions for reproducibility logs."""
    import datasets
    import sklearn
    import transformers

    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    total_vram_mb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**2), 2)
        if cuda_available
        else None
    )
    return {
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda if cuda_available else None,
        "bf16_supported": bool(cuda_available and torch.cuda.is_bf16_supported()),
        "gpu_name": gpu_name,
        "gpu_total_vram_mb": total_vram_mb,
        "transformers": transformers.__version__,
        "datasets": datasets.__version__,
        "scikit_learn": sklearn.__version__,
    }


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    """Save JSON artifact with UTF-8 encoding."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return out
