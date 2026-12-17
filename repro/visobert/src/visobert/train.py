"""Reproducible ViSoBERT fine-tuning and inference pipeline for UIT-ViHSD.

Faithfully mirrors Nguyen et al. (EMNLP 2023, Section 4.1) and simpletransformers
v0.63.11 defaults while enforcing ViToxic-Robust scientific integrity controls:
- Native SentencePiece BPE tokenizer (avoids transformers>=5 Unigram bug).
- Raw Vietnamese social media text (no word segmentation, preserves emoji/teencode).
- Explicit max_length <= 512 (default 128 per paper).
- Checkpoint selection strictly on dev Macro-F1 (never touches test during training).
- Reloads saved best checkpoint before final dev/test prediction to verify persistence.
- Emits prediction CSVs validated directly by `vitoxic_robust.evaluation.metrics.evaluate`
  and writes a complete run_manifest.json with provenance and resource usage.
"""
from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Sequence

from vitoxic_robust.data.schema import LABELS
from src.visobert.metrics_ext import (
    build_paper_comparison,
    compute_in_memory_metrics,
    evaluate_predictions_with_vitoxic,
)
from src.visobert.tokenizer import (
    DEFAULT_MODEL_ID,
    DEFAULT_REVISION,
    PAPER_MAX_LENGTH,
    NativeViSoBERTTokenizer,
)
from src.visobert.vihsd_data import (
    VIHSD_EXPECTED_SPLIT_COUNTS,
    VIHSD_LABEL_ID_TO_STR,
    VIHSD_STR_TO_LABEL_ID,
    ViHSDExample,
    ViHSDTorchDataset,
    ViSoBERTBatchCollator,
    filter_train_empty_examples,
    load_vihsd_split,
    sha256_file,
    write_reference_csv,
)


@dataclass
class ViSoBERTTrainConfig:
    """Configuration for ViSoBERT fine-tuning on UIT-ViHSD."""

    model_name: str = "visobert"
    checkpoint: str = DEFAULT_MODEL_ID
    checkpoint_revision: str | None = DEFAULT_REVISION
    local_files_only: bool = False
    num_labels: int = 3
    seed: int = 42
    deterministic: bool = False

    # Data & preprocessing
    data_dir: str = "data/vihsd"
    data_manifest_path: str = "data/data_manifest.json"
    preprocessing_policy: str = "raw_text_no_word_segmentation"
    empty_text_policy: str = "keep_empty"

    # Paper Section 4.1 + simpletransformers 0.63.11 defaults
    max_length: int = PAPER_MAX_LENGTH
    per_device_train_batch_size: int = 40
    per_device_eval_batch_size: int = 64
    gradient_accumulation_steps: int = 1
    num_train_epochs: int = 10
    learning_rate: float = 2e-5
    adam_epsilon: float = 1e-8
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    weight_decay: float = 0.0
    warmup_ratio: float = 0.06
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    metric_for_best_model: str = "macro_f1"
    early_stopping_patience: int = 0  # 0 disables early stopping (run all 10 epochs)

    # Hardware & precision
    device: str = "auto"  # auto | cuda | cpu
    precision: str = "fp32"  # fp32 | fp16 | bf16
    num_workers: int = 0
    log_every_steps: int = 50

    # Smoke-test / subset guards (explicitly tagged as NOT benchmark results)
    max_train_samples: int | None = None
    max_dev_samples: int | None = None
    max_test_samples: int | None = None
    smoke_test: bool = False

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    @property
    def is_smoke_or_subset(self) -> bool:
        return bool(
            self.smoke_test
            or self.max_train_samples is not None
            or self.max_dev_samples is not None
            or self.max_test_samples is not None
        )


def load_config_from_yaml(yaml_path: str | Path) -> ViSoBERTTrainConfig:
    """Load ViSoBERTTrainConfig from a structured configs/visobert.yaml file."""
    import yaml

    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    training = raw.get("training", {})
    data = raw.get("data", {})
    preprocessing = raw.get("preprocessing", {})
    hardware = raw.get("hardware", {})

    return ViSoBERTTrainConfig(
        model_name=str(raw.get("model", "visobert")),
        checkpoint=str(raw.get("checkpoint", DEFAULT_MODEL_ID)),
        checkpoint_revision=raw.get("checkpoint_revision", DEFAULT_REVISION),
        local_files_only=bool(raw.get("local_files_only", False)),
        num_labels=int(raw.get("num_labels", 3)),
        seed=int(raw.get("seed", 42)),
        deterministic=bool(raw.get("deterministic", False)),
        data_dir=str(data.get("local_dir", "data/vihsd")),
        data_manifest_path=str(data.get("manifest_path", "data/data_manifest.json")),
        preprocessing_policy=str(
            preprocessing.get("policy", "raw_text_no_word_segmentation")
        ),
        empty_text_policy=str(data.get("empty_text_policy", "keep_empty")),
        max_length=int(training.get("max_length", PAPER_MAX_LENGTH)),
        per_device_train_batch_size=int(training.get("per_device_train_batch_size", 40)),
        per_device_eval_batch_size=int(training.get("per_device_eval_batch_size", 64)),
        gradient_accumulation_steps=int(training.get("gradient_accumulation_steps", 1)),
        num_train_epochs=int(training.get("num_train_epochs", 10)),
        learning_rate=float(training.get("learning_rate", 2e-5)),
        adam_epsilon=float(training.get("adam_epsilon", 1e-8)),
        adam_beta1=float(training.get("adam_beta1", 0.9)),
        adam_beta2=float(training.get("adam_beta2", 0.999)),
        weight_decay=float(training.get("weight_decay", 0.0)),
        warmup_ratio=float(training.get("warmup_ratio", 0.06)),
        warmup_steps=int(training.get("warmup_steps", 0)),
        max_grad_norm=float(training.get("max_grad_norm", 1.0)),
        metric_for_best_model=str(training.get("metric_for_best_model", "macro_f1")),
        early_stopping_patience=int(training.get("early_stopping_patience", 0)),
        device=str(hardware.get("device", "auto")),
        precision=str(hardware.get("precision", "fp32")),
        num_workers=int(hardware.get("num_workers", 0)),
        log_every_steps=int(training.get("log_every_steps", 50)),
    )


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_spec: str) -> Any:
    import torch

    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            f"Requested device={device_spec!r}, but torch.cuda.is_available() is False."
        )
    return torch.device(device_spec)


def _git_provenance(repo_root: Path | None = None) -> dict[str, Any]:
    cwd = repo_root or Path.cwd()
    info: dict[str, Any] = {"commit_sha": None, "is_dirty": None, "branch": None}
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=cwd,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        )
        info["commit_sha"] = sha
        info["branch"] = branch
        info["is_dirty"] = bool(status.strip())
    except Exception:
        pass
    return info


def _environment_info(device: Any) -> dict[str, Any]:
    import sentencepiece
    import torch
    import transformers

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_used": str(device),
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        ),
        "transformers": transformers.__version__,
        "sentencepiece": sentencepiece.__version__,
    }
    for pkg in ("huggingface_hub", "numpy", "yaml", "tqdm"):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            info[pkg] = "not_installed"
    return info


def build_visobert_classifier(
    checkpoint: str | Path,
    *,
    revision: str | None = DEFAULT_REVISION,
    num_labels: int = 3,
    local_files_only: bool = False,
) -> Any:
    """Instantiate XLMRobertaForSequenceClassification with ViHSD label mapping."""
    from transformers import AutoConfig, XLMRobertaForSequenceClassification

    is_local = Path(str(checkpoint)).is_dir()
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if not is_local and revision:
        kwargs["revision"] = revision

    config = AutoConfig.from_pretrained(
        str(checkpoint),
        num_labels=num_labels,
        id2label={int(k): v for k, v in VIHSD_LABEL_ID_TO_STR.items()},
        label2id={k: int(v) for k, v in VIHSD_STR_TO_LABEL_ID.items()},
        **kwargs,
    )
    model = XLMRobertaForSequenceClassification.from_pretrained(
        str(checkpoint),
        config=config,
        **kwargs,
    )
    return model


def _select_stratified_subset(
    examples: Sequence[ViHSDExample],
    limit: int | None,
) -> list[ViHSDExample]:
    """Deterministically slice a balanced subset for smoke tests only."""
    if limit is None or limit >= len(examples):
        return list(examples)
    by_label: dict[int, list[ViHSDExample]] = {0: [], 1: [], 2: []}
    for ex in examples:
        by_label[ex.label_id].append(ex)

    chosen: list[ViHSDExample] = []
    # Round-robin across classes so smoke tests cover all 3 ViHSD labels.
    idx = 0
    while len(chosen) < limit:
        added = False
        for label_id in (0, 1, 2):
            bucket = by_label[label_id]
            if idx < len(bucket) and len(chosen) < limit:
                chosen.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1
    chosen.sort(key=lambda ex: ex.source_row_index)
    return chosen


def _run_inference(
    model: Any,
    dataloader: Any,
    device: Any,
    *,
    amp_enabled: bool = False,
    amp_dtype: Any = None,
) -> dict[str, Any]:
    """Run forward-only inference and return loss, predicted IDs, and class probabilities."""
    import torch

    model.eval()
    total_loss = 0.0
    total_examples = 0
    gold_ids: list[int] = []
    pred_ids: list[int] = []
    probs_list: list[list[float]] = []
    example_ids: list[str] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if amp_enabled and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            batch_size = labels.size(0)
            total_loss += float(outputs.loss.detach().item()) * batch_size
            total_examples += batch_size

            logits = outputs.logits.detach().float()
            probs = torch.softmax(logits, dim=-1).cpu().tolist()
            preds = torch.argmax(logits, dim=-1).cpu().tolist()

            gold_ids.extend(labels.detach().cpu().tolist())
            pred_ids.extend(preds)
            probs_list.extend(probs)
            example_ids.extend(batch["example_ids"])

    avg_loss = total_loss / total_examples if total_examples else 0.0
    metrics = compute_in_memory_metrics(gold_ids, pred_ids)
    metrics["loss"] = avg_loss
    return {
        "metrics": metrics,
        "example_ids": example_ids,
        "gold_ids": gold_ids,
        "pred_ids": pred_ids,
        "probabilities": probs_list,
    }


def write_prediction_artifacts(
    output_dir: Path,
    split: str,
    model_name: str,
    seed: int,
    inference_output: dict[str, Any],
) -> tuple[Path, Path]:
    """Write ViToxic-Robust compliant predictions CSV and probabilities CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_csv = output_dir / f"predictions_{split}.csv"
    prob_csv = output_dir / f"probabilities_{split}.csv"

    with pred_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["example_id", "gold_label", "predicted_label", "model_name", "split", "seed"]
        )
        for ex_id, g_id, p_id in zip(
            inference_output["example_ids"],
            inference_output["gold_ids"],
            inference_output["pred_ids"],
        ):
            writer.writerow(
                [
                    ex_id,
                    VIHSD_LABEL_ID_TO_STR[g_id],
                    VIHSD_LABEL_ID_TO_STR[p_id],
                    model_name,
                    split,
                    str(seed),
                ]
            )

    with prob_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "example_id",
                "gold_label",
                "predicted_label",
                *(f"prob_{label}" for label in LABELS),
                "model_name",
                "split",
                "seed",
            ]
        )
        for ex_id, g_id, p_id, probs in zip(
            inference_output["example_ids"],
            inference_output["gold_ids"],
            inference_output["pred_ids"],
            inference_output["probabilities"],
        ):
            writer.writerow(
                [
                    ex_id,
                    VIHSD_LABEL_ID_TO_STR[g_id],
                    VIHSD_LABEL_ID_TO_STR[p_id],
                    *(f"{float(prob):.6f}" for prob in probs),
                    model_name,
                    split,
                    str(seed),
                ]
            )

    return pred_csv, prob_csv


def _resolve_amp(device: Any, precision: str) -> tuple[bool, Any, bool]:
    import torch

    if precision == "fp32" or device.type != "cuda":
        return False, None, False
    if precision == "fp16":
        return True, torch.float16, True
    if precision == "bf16":
        return True, torch.bfloat16, False
    raise ValueError(f"Unsupported precision {precision!r}; choose fp32, fp16, or bf16.")


def train_and_evaluate(
    cfg: ViSoBERTTrainConfig,
    output_dir: str | Path,
    *,
    cli_command: list[str] | None = None,
    tokenizer_override: NativeViSoBERTTokenizer | None = None,
    model_override: Any | None = None,
) -> dict[str, Any]:
    """Train ViSoBERT on ViHSD, select best dev checkpoint, evaluate dev & test."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    t_start = time.perf_counter()
    started_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def _log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(msg + "\n")

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    device = resolve_device(cfg.device)
    amp_enabled, amp_dtype, use_grad_scaler = _resolve_amp(device, cfg.precision)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    _log("=" * 76)
    _log(
        "ViSoBERT on UIT-ViHSD — "
        + ("SMOKE TEST (NOT A BENCHMARK RESULT)" if cfg.is_smoke_or_subset else "FULL REPRODUCTION RUN")
    )
    _log("=" * 76)
    _log(
        f"Checkpoint: {cfg.checkpoint} (rev={cfg.checkpoint_revision}) | "
        f"Device: {device} | Precision: {cfg.precision} (amp={amp_enabled}) | Seed: {cfg.seed}"
    )
    _log(
        f"Hyperparams: lr={cfg.learning_rate}, eps={cfg.adam_epsilon}, wd={cfg.weight_decay}, "
        f"bs={cfg.per_device_train_batch_size}x{cfg.gradient_accumulation_steps}"
        f"={cfg.effective_batch_size}, max_len={cfg.max_length}, epochs={cfg.num_train_epochs}"
    )

    # 1. Load tokenizer (Native SentencePiece BPE — immune to transformers>=5 Unigram bug)
    tokenizer = tokenizer_override or NativeViSoBERTTokenizer.from_pretrained(
        cfg.checkpoint,
        revision=cfg.checkpoint_revision,
        local_files_only=cfg.local_files_only,
    )
    _log(
        f"Tokenizer: NativeViSoBERTTokenizer (spm_pieces={len(tokenizer.sp)}, "
        f"vocab={tokenizer.vocab_size}, model_type={tokenizer.spm_proto_info['model_type_name']})"
    )

    # 2. Load official ViHSD splits (raw text preserved)
    data_root = Path(cfg.data_dir)
    train_raw = load_vihsd_split(data_root / "train.csv", "train")
    dev_raw = load_vihsd_split(data_root / "dev.csv", "dev")
    test_raw = load_vihsd_split(data_root / "test.csv", "test")

    train_filtered, dropped_empty_train = filter_train_empty_examples(
        train_raw, cfg.empty_text_policy
    )

    # Subset only when smoke-testing (never alter official splits in a full run)
    if cfg.smoke_test:
        max_tr = cfg.max_train_samples or 24
        max_dv = cfg.max_dev_samples or 12
        max_te = cfg.max_test_samples or 12
    else:
        max_tr = cfg.max_train_samples
        max_dv = cfg.max_dev_samples
        max_te = cfg.max_test_samples

    train_examples = _select_stratified_subset(train_filtered, max_tr)
    dev_examples = _select_stratified_subset(dev_raw, max_dv)
    test_examples = _select_stratified_subset(test_raw, max_te)

    # Frozen reference CSVs (in smoke/subset mode write isolated smoke reference files)
    if cfg.is_smoke_or_subset:
        ref_dev_path = write_reference_csv(dev_examples, out_dir / "smoke_reference_dev.csv")
        ref_test_path = write_reference_csv(test_examples, out_dir / "smoke_reference_test.csv")
    else:
        ref_dev_path = data_root / "reference_dev.csv"
        ref_test_path = data_root / "reference_test.csv"
        if not ref_dev_path.is_file():
            ref_dev_path = write_reference_csv(dev_examples, ref_dev_path)
        if not ref_test_path.is_file():
            ref_test_path = write_reference_csv(test_examples, ref_test_path)

    _log(
        f"Splits loaded: train={len(train_examples)} (raw={len(train_raw)}, "
        f"dropped_empty={dropped_empty_train}), dev={len(dev_examples)}, test={len(test_examples)}"
    )

    collator = ViSoBERTBatchCollator(tokenizer, max_length=cfg.max_length)
    train_generator = torch.Generator()
    train_generator.manual_seed(cfg.seed)

    train_loader = DataLoader(
        ViHSDTorchDataset(train_examples),
        batch_size=cfg.per_device_train_batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        generator=train_generator,
    )
    dev_loader = DataLoader(
        ViHSDTorchDataset(dev_examples),
        batch_size=cfg.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        ViHSDTorchDataset(test_examples),
        batch_size=cfg.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # 3. Build model, optimizer, and linear warmup/decay scheduler
    model = model_override or build_visobert_classifier(
        cfg.checkpoint,
        revision=cfg.checkpoint_revision,
        num_labels=cfg.num_labels,
        local_files_only=cfg.local_files_only,
    )
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _log(f"Model: {model.__class__.__name__} ({total_params:,} params, {trainable_params:,} trainable)")

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not any(nd in n for nd in no_decay)
            ],
            "weight_decay": cfg.weight_decay,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and any(nd in n for nd in no_decay)
            ],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(
        optimizer_grouped_parameters,
        lr=cfg.learning_rate,
        betas=(cfg.adam_beta1, cfg.adam_beta2),
        eps=cfg.adam_epsilon,
    )

    num_batches = len(train_loader)
    steps_per_epoch = math.ceil(num_batches / cfg.gradient_accumulation_steps)
    total_optimizer_steps = max(1, steps_per_epoch * cfg.num_train_epochs)
    warmup_steps = (
        cfg.warmup_steps
        if cfg.warmup_steps > 0
        else int(round(total_optimizer_steps * cfg.warmup_ratio))
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_optimizer_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    _log(
        f"Schedule: {num_batches} micro-batches/epoch, {steps_per_epoch} opt steps/epoch, "
        f"total_opt_steps={total_optimizer_steps}, warmup_steps={warmup_steps}"
    )

    # 4. Epoch training loop with strict dev-only checkpoint selection
    best_model_dir = out_dir / "best_model"
    best_score = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, cfg.num_train_epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)

        running_loss = 0.0
        seen_samples = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            # Exact window divisor handles the final partial accumulation window unbiasedly
            window_start = ((step_idx - 1) // cfg.gradient_accumulation_steps) * cfg.gradient_accumulation_steps
            window_len = min(cfg.gradient_accumulation_steps, num_batches - window_start)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if amp_enabled and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}, step {step_idx}: {loss_val}")

            batch_sz = labels.size(0)
            running_loss += loss_val * batch_sz
            seen_samples += batch_sz

            scaled_loss = loss / float(window_len)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            is_update_step = (step_idx % cfg.gradient_accumulation_steps == 0) or (step_idx == num_batches)
            if is_update_step:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                if cfg.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if cfg.log_every_steps > 0 and (
                    global_step % cfg.log_every_steps == 0 or step_idx == num_batches
                ):
                    current_lr = scheduler.get_last_lr()[0]
                    _log(
                        f"  [Epoch {epoch}/{cfg.num_train_epochs} | step {global_step}/{total_optimizer_steps}] "
                        f"train_loss={running_loss / seen_samples:.4f} lr={current_lr:.2e}"
                    )

        train_loss = running_loss / seen_samples if seen_samples else 0.0
        dev_eval = _run_inference(
            model, dev_loader, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype
        )
        dev_m = dev_eval["metrics"]
        ep_elapsed = time.perf_counter() - ep_t0

        metric_value = float(dev_m[cfg.metric_for_best_model])
        improved = (epoch == 1) or (metric_value > best_score)
        if improved:
            best_score = metric_value
            best_epoch = epoch
            epochs_without_improvement = 0
            best_model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)
        else:
            epochs_without_improvement += 1

        epoch_record = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": round(train_loss, 6),
            "dev_loss": round(float(dev_m["loss"]), 6),
            "dev_macro_f1": round(float(dev_m["macro_f1"]), 6),
            "dev_weighted_f1": round(float(dev_m["weighted_f1"]), 6),
            "dev_accuracy": round(float(dev_m["accuracy"]), 6),
            "dev_hate_recall": round(float(dev_m["hate_recall"]), 6),
            "is_best_checkpoint": improved,
            "elapsed_s": round(ep_elapsed, 3),
        }
        history.append(epoch_record)
        _log(
            f"Epoch {epoch:02d}/{cfg.num_train_epochs:02d} ({ep_elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} | dev_loss={dev_m['loss']:.4f} | "
            f"dev_MF1={dev_m['macro_f1']*100:.2f}% | dev_WF1={dev_m['weighted_f1']*100:.2f}% | "
            f"dev_Acc={dev_m['accuracy']*100:.2f}% | dev_HATE_R={dev_m['hate_recall']*100:.2f}%"
            + ("  <-- BEST" if improved else "")
        )

        if cfg.early_stopping_patience > 0 and epochs_without_improvement >= cfg.early_stopping_patience:
            _log(
                f"Early stopping triggered after {epochs_without_improvement} epochs "
                f"without dev {cfg.metric_for_best_model} improvement."
            )
            break

    (out_dir / "train_history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 5. Reload best checkpoint from disk (verifies persistence) and evaluate dev + test
    _log(f"\nReloading best checkpoint from epoch {best_epoch} ({best_model_dir}) for final evaluation...")
    reloaded_tokenizer = NativeViSoBERTTokenizer.from_pretrained(best_model_dir)
    reloaded_model = build_visobert_classifier(
        best_model_dir,
        revision=None,
        num_labels=cfg.num_labels,
        local_files_only=True,
    )
    reloaded_model.to(device)
    eval_collator = ViSoBERTBatchCollator(reloaded_tokenizer, max_length=cfg.max_length)
    final_dev_loader = DataLoader(
        ViHSDTorchDataset(dev_examples),
        batch_size=cfg.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=eval_collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    final_test_loader = DataLoader(
        ViHSDTorchDataset(test_examples),
        batch_size=cfg.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=eval_collator,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    dev_final = _run_inference(
        reloaded_model, final_dev_loader, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype
    )
    test_final = _run_inference(
        reloaded_model, final_test_loader, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype
    )

    dev_pred_csv, dev_prob_csv = write_prediction_artifacts(
        out_dir, "dev", cfg.model_name, cfg.seed, dev_final
    )
    test_pred_csv, test_prob_csv = write_prediction_artifacts(
        out_dir, "test", cfg.model_name, cfg.seed, test_final
    )

    dev_official = evaluate_predictions_with_vitoxic(
        dev_pred_csv, ref_dev_path, out_dir / "eval_dev"
    )
    test_official = evaluate_predictions_with_vitoxic(
        test_pred_csv, ref_test_path, out_dir / "eval_test"
    )

    total_elapsed = time.perf_counter() - t_start
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        if device.type == "cuda"
        else None
    )

    comparison = build_paper_comparison(
        test_official, is_smoke_test=cfg.is_smoke_or_subset
    )

    manifest_file = Path(cfg.data_manifest_path)
    dataset_manifest_sha = sha256_file(manifest_file) if manifest_file.is_file() else None

    official_full_split_sizes = (
        len(train_raw) == VIHSD_EXPECTED_SPLIT_COUNTS["train"]
        and len(dev_examples) == VIHSD_EXPECTED_SPLIT_COUNTS["dev"]
        and len(test_examples) == VIHSD_EXPECTED_SPLIT_COUNTS["test"]
    )

    run_manifest = {
        "started_at_utc": started_at_utc,
        "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit_status": 0,
        "is_smoke_or_subset": cfg.is_smoke_or_subset,
        "matches_official_vihsd_split_counts": official_full_split_sizes and not cfg.is_smoke_or_subset,
        "command": cli_command or sys.argv,
        "git": _git_provenance(),
        "environment": _environment_info(device),
        "runtime": {
            "total_seconds": round(total_elapsed, 3),
            "peak_vram_mb": peak_vram_mb,
        },
        "config": asdict(cfg),
        "tokenizer": reloaded_tokenizer.metadata(),
        "dataset": {
            "data_dir": str(data_root),
            "manifest_path": str(manifest_file) if manifest_file.is_file() else None,
            "manifest_sha256": dataset_manifest_sha,
            "split_csv_sha256": {
                split: sha256_file(data_root / f"{split}.csv")
                for split in ("train", "dev", "test")
            },
            "train_rows_used": len(train_examples),
            "dev_rows_used": len(dev_examples),
            "test_rows_used": len(test_examples),
            "dropped_empty_train_rows": dropped_empty_train,
        },
        "checkpoint_selection": {
            "metric": cfg.metric_for_best_model,
            "selection_split": "dev",
            "used_test_for_selection": False,
            "best_epoch": best_epoch,
            "best_dev_score": round(best_score, 6),
            "best_model_dir": str(best_model_dir),
        },
        "artifacts": {
            "train_log": str(log_path),
            "train_history": str(out_dir / "train_history.json"),
            "predictions_dev": str(dev_pred_csv),
            "probabilities_dev": str(dev_prob_csv),
            "predictions_test": str(test_pred_csv),
            "probabilities_test": str(test_prob_csv),
            "eval_dev_metrics": str(out_dir / "eval_dev" / "metrics.json"),
            "eval_test_metrics": str(out_dir / "eval_test" / "metrics.json"),
        },
    }
    (out_dir / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "result_type": comparison["result_type"],
        "model_name": cfg.model_name,
        "seed": cfg.seed,
        "best_epoch": best_epoch,
        "dev_metrics": dev_official,
        "test_metrics": test_official,
        "paper_comparison": comparison,
        "runtime_seconds": round(total_elapsed, 3),
        "peak_vram_mb": peak_vram_mb,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    _log("\n" + "=" * 76)
    _log(f"FINAL RESULTS [{summary['result_type']}] (best_epoch={best_epoch}, seed={cfg.seed}):")
    _log(
        f"  DEV  (n={dev_official['support']}): "
        f"MF1={dev_official['macro_f1']*100:.2f}% | WF1={dev_official['weighted_f1']*100:.2f}% | "
        f"Acc={dev_official['accuracy']*100:.2f}% | HATE_R={dev_official['hate_recall']*100:.2f}%"
    )
    _log(
        f"  TEST (n={test_official['support']}): "
        f"MF1={test_official['macro_f1']*100:.2f}% | WF1={test_official['weighted_f1']*100:.2f}% | "
        f"Acc={test_official['accuracy']*100:.2f}% | HATE_R={test_official['hate_recall']*100:.2f}%"
    )
    if comparison["delta_vs_literature_percentage_points"] is not None:
        d = comparison["delta_vs_literature_percentage_points"]
        _log(
            f"  Delta vs Paper Table 4 [LITERATURE 68.77% MF1]: "
            f"MF1={d['macro_f1_pp']:+.2f} pp | WF1={d['weighted_f1_pp']:+.2f} pp | Acc={d['accuracy_pp']:+.2f} pp"
        )
    _log(f"Saved artifacts to: {out_dir.resolve()} (elapsed {total_elapsed:.1f}s)")
    _log("=" * 76)

    return summary


def predict_from_checkpoint(
    checkpoint_dir: str | Path,
    input_csv: str | Path,
    split: str,
    output_dir: str | Path,
    *,
    reference_csv: str | Path | None = None,
    model_name: str = "visobert",
    seed: int = 42,
    max_length: int = PAPER_MAX_LENGTH,
    batch_size: int = 64,
    device_spec: str = "auto",
    precision: str = "fp32",
) -> dict[str, Any]:
    """Run standalone inference with a saved best_model/ checkpoint on a ViHSD split CSV."""
    from torch.utils.data import DataLoader

    ckpt_dir = Path(checkpoint_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_spec)
    amp_enabled, amp_dtype, _ = _resolve_amp(device, precision)

    tokenizer = NativeViSoBERTTokenizer.from_pretrained(ckpt_dir)
    model = build_visobert_classifier(ckpt_dir, revision=None, local_files_only=True)
    model.to(device)

    examples = load_vihsd_split(input_csv, split)
    loader = DataLoader(
        ViHSDTorchDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=ViSoBERTBatchCollator(tokenizer, max_length=max_length),
        pin_memory=(device.type == "cuda"),
    )

    inf = _run_inference(model, loader, device, amp_enabled=amp_enabled, amp_dtype=amp_dtype)
    pred_csv, prob_csv = write_prediction_artifacts(out_dir, split, model_name, seed, inf)

    eval_result: dict[str, Any] | None = None
    if reference_csv is not None:
        eval_result = evaluate_predictions_with_vitoxic(
            pred_csv, reference_csv, out_dir / f"eval_{split}"
        )

    return {
        "predictions_csv": str(pred_csv),
        "probabilities_csv": str(prob_csv),
        "in_memory_metrics": inf["metrics"],
        "official_evaluation": eval_result,
    }
