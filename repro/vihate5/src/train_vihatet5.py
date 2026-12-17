"""Single-task fine-tuning of ViHateT5-base on ViHSD with dev-only checkpoint selection."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.common import (
    LABEL_ID_TO_NAME,
    format_input_text,
    get_environment_info,
    get_peak_vram_mb,
    load_config,
    load_vihsd_splits,
    reset_vram_stats,
    resolve_torch_dtype,
    save_json,
    set_seed,
)
from src.evaluate import evaluate_checkpoint, run_evaluation
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    get_linear_schedule_with_warmup,
)


def _prepare_seq2seq_dataset(
    raw_split: Any,
    tokenizer: AutoTokenizer,
    text_col: str,
    label_col: str,
    task_prefix: str,
    max_source_length: int,
    max_target_length: int,
) -> Any:
    """Tokenize a ViHSD split into Seq2Seq inputs and target label IDs."""

    def _tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        inputs = [format_input_text(t, task_prefix) for t in batch[text_col]]
        targets = [LABEL_ID_TO_NAME[int(lid)] for lid in batch[label_col]]
        model_inputs = tokenizer(
            inputs,
            max_length=max_source_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=targets,
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return raw_split.map(
        _tokenize,
        batched=True,
        remove_columns=raw_split.column_names,
        desc="Tokenizing ViHSD",
    )


def train(
    cfg: dict[str, Any],
    output_dir: Path,
    epochs_override: int | None = None,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    precision_override: str | None = None,
    grad_ckpt_override: bool | None = None,
) -> dict[str, Any]:
    """Fine-tune tarudesu/ViHateT5-base on ViHSD train/dev and evaluate best dev model on test."""
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = output_dir / "best_model"

    train_cfg = cfg["training"]
    ds_cfg = cfg["dataset"]
    gen_cfg = cfg["generation"]

    base_model_id = cfg["models"]["pretrained_base"]
    local_base = Path(cfg["models"].get("pretrained_base_local", "models/ViHateT5-base-pt"))
    model_source = str(local_base) if (local_base / "model.safetensors").exists() else base_model_id
    num_epochs = epochs_override or int(train_cfg["num_epochs"])
    lr = lr_override or float(train_cfg["learning_rate"])
    batch_size = batch_size_override or int(train_cfg["per_device_train_batch_size"])
    grad_accum = grad_accum_override or int(train_cfg["gradient_accumulation_steps"])
    eval_batch_size = int(train_cfg["per_device_eval_batch_size"])
    max_source_len = int(train_cfg["max_source_length"])
    max_target_len = int(train_cfg["max_target_length"])
    max_new_tokens = int(gen_cfg["max_new_tokens"])
    weight_decay = float(train_cfg["weight_decay"])
    warmup_ratio = float(train_cfg["warmup_ratio"])
    precision = precision_override or str(train_cfg["precision"])
    use_grad_ckpt = (
        grad_ckpt_override
        if grad_ckpt_override is not None
        else bool(train_cfg.get("gradient_checkpointing", False))
    )

    torch_dtype, effective_dtype = resolve_torch_dtype(precision)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_source, dtype=torch_dtype)
    if use_grad_ckpt:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    model.to(device)

    dataset = load_vihsd_splits(cfg)
    train_tok = _prepare_seq2seq_dataset(
        dataset["train"],
        tokenizer=tokenizer,
        text_col=ds_cfg["text_column"],
        label_col=ds_cfg["label_column"],
        task_prefix=ds_cfg["task_prefix"],
        max_source_length=max_source_len,
        max_target_length=max_target_len,
    )

    collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8 if device.type == "cuda" else None,
    )
    train_loader = DataLoader(
        train_tok,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collator,
        generator=torch.Generator().manual_seed(seed),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * num_epochs
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(effective_dtype == "fp16"))

    val_ds = dataset["validation"]
    val_texts = val_ds[ds_cfg["text_column"]]
    val_labels = val_ds[ds_cfg["label_column"]]

    history: list[dict[str, Any]] = []
    best_dev_mf1 = -1.0
    best_epoch = -1
    total_train_start = time.perf_counter()

    try:
        for epoch in range(1, num_epochs + 1):
            model.train()
            reset_vram_stats()
            epoch_start = time.perf_counter()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch_dtype,
                    enabled=(device.type == "cuda" and torch_dtype != torch.float32),
                ):
                    outputs = model(**batch)
                    loss = outputs.loss / grad_accum

                scaler.scale(loss).backward()
                running_loss += float(outputs.loss.detach().item())

                if step % grad_accum == 0 or step == len(train_loader):
                    if effective_dtype == "fp16":
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

                if step % 500 == 0 or step == len(train_loader):
                    elapsed_so_far = time.perf_counter() - epoch_start
                    cur_vram = get_peak_vram_mb()["peak_allocated_mb"]
                    print(
                        f"  [Epoch {epoch}] step {step}/{len(train_loader)} | "
                        f"avg_loss={running_loss/step:.4f} | peak_VRAM={cur_vram} MB | "
                        f"{elapsed_so_far:.1f}s",
                        flush=True,
                    )

            train_epoch_sec = time.perf_counter() - epoch_start
            train_vram = get_peak_vram_mb()
            avg_loss = running_loss / max(len(train_loader), 1)

            dev_eval = evaluate_checkpoint(
                model=model,
                tokenizer=tokenizer,
                texts=val_texts,
                label_ids=val_labels,
                task_prefix=ds_cfg["task_prefix"],
                max_source_length=max_source_len,
                max_new_tokens=max_new_tokens,
                batch_size=eval_batch_size,
                device=device,
            )
            dev_mf1 = float(dev_eval["metrics"]["macro_f1"])
            dev_acc = float(dev_eval["metrics"]["accuracy"])

            epoch_record = {
                "epoch": epoch,
                "train_loss": round(avg_loss, 4),
                "train_seconds": round(train_epoch_sec, 2),
                "train_peak_vram": train_vram,
                "dev_macro_f1": round(dev_mf1, 6),
                "dev_accuracy": round(dev_acc, 6),
                "dev_invalid_outputs": dev_eval["generation_audit"]["invalid_count"],
                "dev_eval_seconds": dev_eval["telemetry"]["runtime_seconds"],
                "dev_eval_peak_vram": {
                    "peak_allocated_mb": dev_eval["telemetry"]["peak_allocated_mb"],
                    "peak_reserved_mb": dev_eval["telemetry"]["peak_reserved_mb"],
                },
            }
            history.append(epoch_record)
            print(
                f"Epoch {epoch}/{num_epochs} | loss={avg_loss:.4f} | "
                f"dev_MF1={dev_mf1*100:.2f}% | train_VRAM={train_vram['peak_allocated_mb']} MB | "
                f"time={train_epoch_sec:.1f}s",
                flush=True,
            )

            if dev_mf1 > best_dev_mf1:
                best_dev_mf1 = dev_mf1
                best_epoch = epoch
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)

    except torch.cuda.OutOfMemoryError as exc:
        oom_info = {
            "status": "OOM_ERROR",
            "error": str(exc),
            "config": {
                "base_model": base_model_id,
                "precision": effective_dtype,
                "batch_size": batch_size,
                "gradient_accumulation_steps": grad_accum,
                "max_source_length": max_source_len,
                "gradient_checkpointing": use_grad_ckpt,
            },
            "completed_epochs": history,
            "vram_at_failure": get_peak_vram_mb(),
            "environment": get_environment_info(),
        }
        save_json(oom_info, output_dir / "oom_error.json")
        raise

    total_train_sec = time.perf_counter() - total_train_start

    # Free training model before loading best dev checkpoint for final dev/test eval
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    final_eval = run_evaluation(
        model_path_or_id=str(best_dir),
        cfg=cfg,
        splits=["validation", "test"],
        output_dir=output_dir / "final_eval",
        precision_override=precision,
        model_role="single_task_finetuned_on_vihsd",
    )

    summary = {
        "experiment": cfg["experiment"]["name"],
        "base_model": base_model_id,
        "model_role": "single_task_finetuned_on_vihsd",
        "seed": seed,
        "hyperparameters": {
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "warmup_ratio": warmup_ratio,
            "num_epochs": num_epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "max_source_length": max_source_len,
            "max_new_tokens": max_new_tokens,
            "precision": effective_dtype,
            "gradient_checkpointing": use_grad_ckpt,
        },
        "best_epoch": best_epoch,
        "best_dev_macro_f1": round(best_dev_mf1, 6),
        "total_train_eval_seconds": round(total_train_sec, 2),
        "epoch_history": history,
        "final_evaluation": final_eval,
        "environment": get_environment_info(),
    }
    save_json(summary, output_dir / "training_summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ViHateT5-base on ViHSD.")
    parser.add_argument("--config", type=Path, default=Path("configs/vihsd_protocol.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/vihatet5_vihsd_st"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--precision", default=None, choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--grad-ckpt", action="store_true", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    summary = train(
        cfg=cfg,
        output_dir=args.output_dir,
        epochs_override=args.epochs,
        lr_override=args.lr,
        batch_size_override=args.batch_size,
        grad_accum_override=args.grad_accum,
        precision_override=args.precision,
        grad_ckpt_override=args.grad_ckpt if args.grad_ckpt else None,
    )
    test_mf1 = summary["final_evaluation"]["splits"]["test"]["metrics"]["macro_f1"] * 100
    dev_mf1 = summary["final_evaluation"]["splits"]["validation"]["metrics"]["macro_f1"] * 100
    print(
        f"Training finished! Best epoch={summary['best_epoch']} | "
        f"dev Macro-F1={dev_mf1:.2f}% | test Macro-F1={test_mf1:.2f}%"
    )


if __name__ == "__main__":
    main()
