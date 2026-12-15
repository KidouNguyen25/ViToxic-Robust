"""Command-line interface for the ViSoBERT UIT-ViHSD reproduction adapter.

Usage:
  python -m src.visobert audit-vihsd ...
  python -m src.visobert train ...
  python -m src.visobert predict ...
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import statistics
import sys
from typing import Any

from src.visobert.tokenizer import (
    DEFAULT_MODEL_ID,
    DEFAULT_REVISION,
    PAPER_MAX_LENGTH,
    NativeViSoBERTTokenizer,
)
from src.visobert.train import (
    ViSoBERTTrainConfig,
    load_config_from_yaml,
    predict_from_checkpoint,
    train_and_evaluate,
)
from src.visobert.vihsd_data import (
    audit_vihsd_dataset,
    download_vihsd_from_hf,
    extract_vihsd_from_zip,
)


def _configure_utf8_console() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.visobert",
        description="ViSoBERT (uitnlp/visobert) reproduction adapter on UIT-ViHSD",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. audit-vihsd
    audit_p = sub.add_parser(
        "audit-vihsd",
        help="Ingest/audit official ViHSD CSVs and emit data_manifest.json + frozen reference CSVs",
    )
    audit_p.add_argument("--data-dir", type=Path, default=Path("data/vihsd"))
    audit_p.add_argument(
        "--from-zip",
        type=Path,
        default=None,
        help="Optional local ViHSD zip (direct vihsd.zip or GitHub vihsd-main.zip) to extract first",
    )
    audit_p.add_argument(
        "--from-hf",
        action="store_true",
        help="Download gated uitnlp/vihsd CSVs from Hugging Face Hub (requires HF_TOKEN)",
    )
    audit_p.add_argument("--hf-repo", type=str, default="uitnlp/vihsd")
    audit_p.add_argument("--hf-revision", type=str, default=None)
    audit_p.add_argument("--hf-token", type=str, default=None)
    audit_p.add_argument("--overwrite", action="store_true")
    audit_p.add_argument("--manifest-output", type=Path, default=Path("data/data_manifest.json"))
    audit_p.add_argument("--audit-output", type=Path, default=Path("data/vihsd/audit_report.json"))
    audit_p.add_argument("--checkpoint", type=str, default=DEFAULT_MODEL_ID)
    audit_p.add_argument("--checkpoint-revision", type=str, default=DEFAULT_REVISION)
    audit_p.add_argument("--local-files-only", action="store_true")
    audit_p.add_argument(
        "--skip-token-length-audit",
        action="store_true",
        help="Skip train/dev NativeViSoBERTTokenizer length statistics",
    )

    # 2. train
    train_p = sub.add_parser(
        "train",
        help="Fine-tune ViSoBERT on UIT-ViHSD and evaluate dev/test via ViToxic-Robust evaluator",
    )
    train_p.add_argument("--config", type=Path, default=Path("configs/visobert.yaml"))
    train_p.add_argument("--data-dir", type=Path, default=None)
    train_p.add_argument("--output-dir", type=Path, required=True)
    train_p.add_argument("--checkpoint", type=str, default=None)
    train_p.add_argument("--checkpoint-revision", type=str, default=None)
    train_p.add_argument("--local-files-only", action="store_true")
    train_p.add_argument("--seed", type=int, default=None)
    train_p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run multiple seeds sequentially into output_dir/seed_<S> and aggregate mean/std",
    )
    train_p.add_argument("--deterministic", action="store_true")
    train_p.add_argument("--device", type=str, default=None, choices=["auto", "cuda", "cpu"])
    train_p.add_argument("--precision", type=str, default=None, choices=["fp32", "fp16", "bf16"])
    train_p.add_argument("--batch-size", type=int, default=None)
    train_p.add_argument("--eval-batch-size", type=int, default=None)
    train_p.add_argument("--grad-accum", type=int, default=None)
    train_p.add_argument("--epochs", type=int, default=None)
    train_p.add_argument("--lr", type=float, default=None)
    train_p.add_argument("--weight-decay", type=float, default=None)
    train_p.add_argument("--warmup-ratio", type=float, default=None)
    train_p.add_argument("--max-length", type=int, default=None)
    train_p.add_argument(
        "--empty-text-policy",
        type=str,
        default=None,
        choices=["keep_empty", "drop_train_only"],
    )
    train_p.add_argument("--early-stopping-patience", type=int, default=None)
    train_p.add_argument("--log-every-steps", type=int, default=None)
    train_p.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a small pipeline smoke test (explicitly tagged SMOKE_TEST_NOT_BENCHMARK)",
    )
    train_p.add_argument("--max-train-samples", type=int, default=None)
    train_p.add_argument("--max-dev-samples", type=int, default=None)
    train_p.add_argument("--max-test-samples", type=int, default=None)

    # 3. predict
    pred_p = sub.add_parser(
        "predict",
        help="Run inference from a saved best_model/ checkpoint and export ViToxic-Robust CSVs",
    )
    pred_p.add_argument("--checkpoint-dir", type=Path, required=True)
    pred_p.add_argument("--input-csv", type=Path, required=True)
    pred_p.add_argument("--split", type=str, required=True, choices=["train", "dev", "test"])
    pred_p.add_argument("--output-dir", type=Path, required=True)
    pred_p.add_argument("--reference-csv", type=Path, default=None)
    pred_p.add_argument("--model-name", type=str, default="visobert")
    pred_p.add_argument("--seed", type=int, default=42)
    pred_p.add_argument("--max-length", type=int, default=PAPER_MAX_LENGTH)
    pred_p.add_argument("--batch-size", type=int, default=64)
    pred_p.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    pred_p.add_argument("--precision", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])

    return parser


def _aggregate_multi_seed(summaries: list[dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    def _stats(values: list[float]) -> dict[str, float]:
        mean_val = statistics.mean(values)
        std_val = statistics.stdev(values) if len(values) > 1 else 0.0
        return {"mean": round(mean_val, 6), "std": round(std_val, 6)}

    agg: dict[str, Any] = {
        "result_type": summaries[0]["result_type"],
        "seeds": [s["seed"] for s in summaries],
        "num_runs": len(summaries),
        "dev": {},
        "test": {},
        "per_seed": [
            {
                "seed": s["seed"],
                "best_epoch": s["best_epoch"],
                "dev_macro_f1": s["dev_metrics"]["macro_f1"],
                "test_macro_f1": s["test_metrics"]["macro_f1"],
                "test_weighted_f1": s["test_metrics"]["weighted_f1"],
                "test_accuracy": s["test_metrics"]["accuracy"],
                "test_hate_recall": s["test_metrics"]["hate_recall"],
            }
            for s in summaries
        ],
    }
    for split_key, metric_key in (("dev", "dev_metrics"), ("test", "test_metrics")):
        for field in ("macro_f1", "weighted_f1", "accuracy", "hate_recall"):
            vals = [float(s[metric_key][field]) for s in summaries]
            agg[split_key][field] = _stats(vals)

    out_path = output_dir / "multi_seed_summary.json"
    out_path.write_text(json.dumps(agg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return agg


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_console()
    args = _build_parser().parse_args(argv)

    if args.command == "audit-vihsd":
        source_info: dict[str, Any] | None = None
        if args.from_zip is not None:
            source_info = extract_vihsd_from_zip(
                args.from_zip, args.data_dir, overwrite=args.overwrite
            )
        elif args.from_hf:
            source_info = download_vihsd_from_hf(
                args.data_dir,
                repo_id=args.hf_repo,
                revision=args.hf_revision,
                token=args.hf_token,
            )

        tokenizer = None
        if not args.skip_token_length_audit:
            tokenizer = NativeViSoBERTTokenizer.from_pretrained(
                args.checkpoint,
                revision=args.checkpoint_revision,
                local_files_only=args.local_files_only,
            )

        report = audit_vihsd_dataset(
            args.data_dir,
            manifest_output=args.manifest_output,
            audit_output=args.audit_output,
            write_references=True,
            tokenizer=tokenizer,
            source_info=source_info,
        )
        print("ViHSD audit completed:")
        for split in ("train", "dev", "test"):
            sp = report["splits"][split]
            counts = {k: v["count"] for k, v in sp["label_distribution"].items()}
            print(
                f"  {split:5s}: rows={sp['rows']} (expected={sp['expected_rows']}) | "
                f"labels={counts} | empty={sp['empty_or_whitespace_text_count']} | "
                f"within_exact_dups={sp['within_split_exact_duplicate_rows']}"
            )
        for pair, stats in report["cross_split_leakage"].items():
            print(
                f"  leakage {pair}: exact_shared={stats['shared_unique_exact_texts']}, "
                f"norm_shared={stats['shared_unique_normalized_texts']}, "
                f"exact_label_conflicts={stats['exact_label_conflicts']}"
            )
        if report["token_length_audit_train_dev_only"] is not None:
            for split in ("train", "dev"):
                tl = report["token_length_audit_train_dev_only"][split]
                print(
                    f"  token_len {split:5s}: p50={tl['p50']}, p95={tl['p95']}, p99={tl['p99']}, "
                    f"max={tl['max']}, >128={tl['truncation']['128']['count']} "
                    f"({tl['truncation']['128']['ratio']*100:.2f}%)"
                )
        print(f"Manifest written to: {args.manifest_output}")
        print(f"Audit report written to: {args.audit_output}")
        return 0

    if args.command == "train":
        if args.config is not None and args.config.is_file():
            cfg = load_config_from_yaml(args.config)
        else:
            cfg = ViSoBERTTrainConfig()

        overrides: dict[str, Any] = {}
        mapping = {
            "data_dir": str(args.data_dir) if args.data_dir is not None else None,
            "checkpoint": args.checkpoint,
            "checkpoint_revision": args.checkpoint_revision,
            "seed": args.seed,
            "device": args.device,
            "precision": args.precision,
            "per_device_train_batch_size": args.batch_size,
            "per_device_eval_batch_size": args.eval_batch_size,
            "gradient_accumulation_steps": args.grad_accum,
            "num_train_epochs": args.epochs,
            "learning_rate": args.lr,
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "max_length": args.max_length,
            "empty_text_policy": args.empty_text_policy,
            "early_stopping_patience": args.early_stopping_patience,
            "log_every_steps": args.log_every_steps,
            "max_train_samples": args.max_train_samples,
            "max_dev_samples": args.max_dev_samples,
            "max_test_samples": args.max_test_samples,
        }
        for key, value in mapping.items():
            if value is not None:
                overrides[key] = value
        if args.local_files_only:
            overrides["local_files_only"] = True
        if args.deterministic:
            overrides["deterministic"] = True
        if args.smoke_test:
            overrides["smoke_test"] = True
            if "num_train_epochs" not in overrides:
                overrides["num_train_epochs"] = 1
            if "per_device_train_batch_size" not in overrides:
                overrides["per_device_train_batch_size"] = 8
            if "log_every_steps" not in overrides:
                overrides["log_every_steps"] = 1

        cfg = replace(cfg, **overrides)

        if args.seeds:
            summaries = []
            for seed in args.seeds:
                seed_cfg = replace(cfg, seed=seed)
                summaries.append(
                    train_and_evaluate(
                        seed_cfg,
                        args.output_dir / f"seed_{seed}",
                        cli_command=sys.argv,
                    )
                )
            agg = _aggregate_multi_seed(summaries, args.output_dir)
            print(
                f"\nMulti-seed summary ({len(summaries)} seeds): "
                f"Test MF1={agg['test']['macro_f1']['mean']*100:.2f}% ± "
                f"{agg['test']['macro_f1']['std']*100:.2f}% | "
                f"WF1={agg['test']['weighted_f1']['mean']*100:.2f}% ± "
                f"{agg['test']['weighted_f1']['std']*100:.2f}% | "
                f"Acc={agg['test']['accuracy']['mean']*100:.2f}% ± "
                f"{agg['test']['accuracy']['std']*100:.2f}%"
            )
        else:
            train_and_evaluate(cfg, args.output_dir, cli_command=sys.argv)
        return 0

    if args.command == "predict":
        result = predict_from_checkpoint(
            args.checkpoint_dir,
            args.input_csv,
            args.split,
            args.output_dir,
            reference_csv=args.reference_csv,
            model_name=args.model_name,
            seed=args.seed,
            max_length=args.max_length,
            batch_size=args.batch_size,
            device_spec=args.device,
            precision=args.precision,
        )
        m = result["official_evaluation"] or result["in_memory_metrics"]
        print(
            f"Prediction complete on {args.split} (n={m['support']}): "
            f"MF1={m['macro_f1']*100:.2f}% | WF1={m['weighted_f1']*100:.2f}% | "
            f"Acc={m['accuracy']*100:.2f}% | HATE_R={m['hate_recall']*100:.2f}%"
        )
        print(f"Wrote: {result['predictions_csv']}")
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
