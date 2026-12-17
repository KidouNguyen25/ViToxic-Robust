"""Evaluate a ViHateT5 Seq2Seq checkpoint on ViHSD dev/test splits with VRAM & timing telemetry."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from src.common import (
    LABEL_ID_TO_NAME,
    compute_classification_metrics,
    format_input_text,
    get_environment_info,
    get_peak_vram_mb,
    load_config,
    load_vihsd_splits,
    normalize_prediction,
    reset_vram_stats,
    resolve_torch_dtype,
    save_json,
    set_seed,
)
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


@torch.inference_mode()
def evaluate_checkpoint(
    model: AutoModelForSeq2SeqLM,
    tokenizer: AutoTokenizer,
    texts: list[str | None],
    label_ids: list[int],
    task_prefix: str,
    max_source_length: int,
    max_new_tokens: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run batched greedy generation and compute protocol metrics + real peak VRAM/runtime."""
    model.eval()
    prefixed = [format_input_text(t, task_prefix) for t in texts]
    y_true = [LABEL_ID_TO_NAME[int(lid)] for lid in label_ids]

    raw_outputs: list[str] = []
    y_pred: list[str] = []
    valid_flags: list[bool] = []
    exact_flags: list[bool] = []
    invalid_examples: list[dict[str, Any]] = []

    reset_vram_stats()
    start_t = time.perf_counter()

    for start in range(0, len(prefixed), batch_size):
        batch_texts = prefixed[start : start + batch_size]
        inputs = tokenizer(
            batch_texts,
            max_length=max_source_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=1,
            do_sample=False,
        )
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)

        for idx_in_batch, raw_pred in enumerate(decoded):
            mapped, is_valid, is_exact = normalize_prediction(raw_pred)
            raw_outputs.append(raw_pred)
            y_pred.append(mapped)
            valid_flags.append(is_valid)
            exact_flags.append(is_exact)
            if not is_valid and len(invalid_examples) < 20:
                global_idx = start + idx_in_batch
                invalid_examples.append(
                    {
                        "index": global_idx,
                        "text": texts[global_idx],
                        "true_label": y_true[global_idx],
                        "raw_output": raw_pred,
                        "fallback_label": mapped,
                    }
                )

    elapsed_sec = time.perf_counter() - start_t
    vram = get_peak_vram_mb()
    metrics = compute_classification_metrics(y_true, y_pred)

    return {
        "num_samples": len(texts),
        "metrics": metrics,
        "generation_audit": {
            "exact_match_count": sum(exact_flags),
            "valid_match_count": sum(valid_flags),
            "invalid_count": len(valid_flags) - sum(valid_flags),
            "invalid_examples": invalid_examples,
        },
        "telemetry": {
            "runtime_seconds": round(elapsed_sec, 3),
            "samples_per_second": round(len(texts) / max(elapsed_sec, 1e-6), 2),
            **vram,
        },
        "predictions": {
            "text": [("" if t is None else str(t)) for t in texts],
            "true_label": y_true,
            "pred_label": y_pred,
            "raw_output": raw_outputs,
            "is_valid": valid_flags,
            "is_exact": exact_flags,
        },
    }


def run_evaluation(
    model_path_or_id: str,
    cfg: dict[str, Any],
    splits: list[str],
    output_dir: Path,
    precision_override: str | None = None,
    batch_size_override: int | None = None,
    max_new_tokens_override: int | None = None,
    model_role: str = "checkpoint",
) -> dict[str, Any]:
    """Load model/tokenizer and evaluate requested ViHSD splits, saving JSON and prediction CSVs."""
    set_seed(int(cfg["experiment"]["seed"]))
    output_dir.mkdir(parents=True, exist_ok=True)

    precision = precision_override or cfg["training"]["precision"]
    torch_dtype, effective_dtype = resolve_torch_dtype(precision)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path_or_id, dtype=torch_dtype).to(
        device
    )

    dataset = load_vihsd_splits(cfg)
    ds_cfg = cfg["dataset"]
    gen_cfg = cfg["generation"]
    train_cfg = cfg["training"]

    batch_size = batch_size_override or int(train_cfg["per_device_eval_batch_size"])
    max_source_len = int(train_cfg["max_source_length"])
    max_new_tokens = max_new_tokens_override or int(gen_cfg["max_new_tokens"])

    report: dict[str, Any] = {
        "model_path_or_id": model_path_or_id,
        "model_role": model_role,
        "seed": int(cfg["experiment"]["seed"]),
        "precision": effective_dtype,
        "batch_size": batch_size,
        "max_source_length": max_source_len,
        "max_new_tokens": max_new_tokens,
        "environment": get_environment_info(),
        "splits": {},
    }

    for split_name in splits:
        ds = dataset[split_name]
        res = evaluate_checkpoint(
            model=model,
            tokenizer=tokenizer,
            texts=ds[ds_cfg["text_column"]],
            label_ids=ds[ds_cfg["label_column"]],
            task_prefix=ds_cfg["task_prefix"],
            max_source_length=max_source_len,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
        preds = res.pop("predictions")
        df = pd.DataFrame(preds)
        df.to_csv(output_dir / f"predictions_{split_name}.csv", index=False, encoding="utf-8-sig")
        report["splits"][split_name] = res

    save_json(report, output_dir / "eval_report.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ViHateT5 checkpoint on ViHSD.")
    parser.add_argument("--model", required=True, help="HF model ID or local checkpoint dir.")
    parser.add_argument("--config", type=Path, default=Path("configs/vihsd_protocol.yaml"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["validation", "test"])
    parser.add_argument("--precision", default=None, choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--model-role", default="checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    report = run_evaluation(
        model_path_or_id=args.model,
        cfg=cfg,
        splits=args.splits,
        output_dir=args.output_dir,
        precision_override=args.precision,
        batch_size_override=args.batch_size,
        max_new_tokens_override=args.max_new_tokens,
        model_role=args.model_role,
    )
    for split, data in report["splits"].items():
        mf1 = data["metrics"]["macro_f1"] * 100
        vram = data["telemetry"]["peak_allocated_mb"]
        sec = data["telemetry"]["runtime_seconds"]
        inv = data["generation_audit"]["invalid_count"]
        print(
            f"[{split}] Macro-F1={mf1:.2f}% | peak_VRAM={vram} MB | "
            f"time={sec}s | invalid_outputs={inv}"
        )


if __name__ == "__main__":
    main()
