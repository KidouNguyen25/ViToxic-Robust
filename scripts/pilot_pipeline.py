from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from vitoxic_robust.evaluation.metrics import evaluate as evaluate_vihsd_metrics
from vitoxic_robust.evaluation.pilot import (
    ANNOTATION_COLUMNS,
    BEHAVIOR_LABELS,
    HATE_LABELS,
    PREDICTION_COLUMNS,
    REFERENCE_COLUMNS,
    evaluate_pilot,
    load_annotations,
    read_csv,
    sha256,
    write_csv,
    write_metrics,
)

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "artifacts" / "runs"
HARD_NORMAL_COLUMNS = [
    "example_id", "gold_behavior", "predicted_behavior", "gold_hate", "predicted_hate",
    "behavior_false_positive", "hate_true_false_positive", "model_name", "split", "seed",
]
EXPECTED_VIHSD_LABELS = {"0": "CLEAN", "1": "OFFENSIVE", "2": "HATE"}


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def display_path(path: str | Path) -> str:
    value = Path(path).resolve()
    try:
        return value.relative_to(ROOT).as_posix()
    except ValueError:
        return str(value)


def command_line() -> str:
    return subprocess.list2cmdline([sys.executable, *sys.argv])


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def ensure_run_path(path: Path) -> None:
    if RUNS not in path.resolve().parents:
        raise ValueError("path must be inside artifacts/runs")


def ensure_new_directory(path: Path) -> None:
    ensure_run_path(path)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty directory: {path}")


def load_config(path: str | Path) -> dict:
    config_path = resolve(path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if config["expected_rows"] != 100:
        raise ValueError("pilot config must require exactly 100 rows")
    if config["split"] != "pilot" or not isinstance(config["seed"], int):
        raise ValueError("pilot config requires split=pilot and an integer seed")
    if tuple(config["behavior_labels"]) != BEHAVIOR_LABELS or tuple(config["hate_labels"]) != HATE_LABELS:
        raise ValueError("DualSense labels differ from the frozen protocol schema")
    vihsd = config["vihsd"]
    if "test" in vihsd or "test" in vihsd.get("files", {}):
        raise ValueError("ViHSD evaluation config must not expose test data")
    if vihsd["split"] != "validation" or vihsd["rows"] != 2672:
        raise ValueError("only the verified 2,672-row ViHSD validation split is supported")
    if {str(key): value for key, value in vihsd["label_id_mapping"].items()} != EXPECTED_VIHSD_LABELS:
        raise ValueError("ViHSD label mapping differs from the verified mapping")
    return config


def init_template(output: str | Path, config: dict) -> dict:
    destination = resolve(output)
    ensure_run_path(destination)
    if destination.suffix.lower() != ".csv":
        raise ValueError("init --output must be a CSV file")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(config["expected_rows"]):
        example_id = f"pilot-{index:06d}"
        rows.append({
            "example_id": example_id, "text": "", "behavior": "", "hate": "",
            "hard_normal": "", "events_json": "[]", "sample_id": example_id,
            "source_type": "SYNTHETIC", "collection_timestamp": "", "license_status": "",
            "training_allowed": "", "redistribution_allowed": "", "external_ai_allowed": "",
            "anonymization_status": "", "risk_level": "", "annotation_provenance": "",
            "retention_until": "", "dataset_version": "pilot-v0", "lifecycle_status": "Collection",
        })
    write_csv(destination, ANNOTATION_COLUMNS, rows)
    return {
        "status": "PASS", "rows": len(rows), "output": str(destination),
        "next": "Fill all annotations and Data Passport fields; blank annotations are not gold data.",
    }


def prepare_run(
    annotations_path: str | Path,
    output: str | Path,
    config: dict,
    config_path: str | Path,
    model_name: str,
) -> dict:
    source = resolve(annotations_path)
    destination = resolve(output)
    ensure_run_path(source)
    ensure_run_path(destination)
    if not model_name.strip():
        raise ValueError("--model-name must be non-empty")
    annotations = load_annotations(source, config["expected_rows"])
    generated = {
        "behavior_reference": destination / "behavior_reference.csv",
        "hate_reference": destination / "hate_reference.csv",
        "behavior_predictions": destination / "behavior_predictions.csv",
        "hate_predictions": destination / "hate_predictions.csv",
        "metadata": destination / "prepare.json",
    }
    if any(path.exists() for path in generated.values()):
        raise FileExistsError("refusing to overwrite prepared pilot files")
    destination.mkdir(parents=True, exist_ok=True)
    behavior_reference = []
    hate_reference = []
    behavior_predictions = []
    hate_predictions = []
    for row in annotations:
        base = {"example_id": row["example_id"], "split": config["split"]}
        behavior_reference.append({**base, "gold_label": row["behavior"]})
        hate_reference.append({**base, "gold_label": row["hate"]})
        prediction_base = {
            **base, "predicted_label": "", "model_name": model_name, "seed": config["seed"]
        }
        behavior_predictions.append({**prediction_base, "gold_label": row["behavior"]})
        hate_predictions.append({**prediction_base, "gold_label": row["hate"]})
    reference_columns = ["example_id", "gold_label", "split"]
    write_csv(generated["behavior_reference"], reference_columns, behavior_reference)
    write_csv(generated["hate_reference"], reference_columns, hate_reference)
    prediction_columns = [
        "example_id", "gold_label", "predicted_label", "model_name", "split", "seed"
    ]
    write_csv(generated["behavior_predictions"], prediction_columns, behavior_predictions)
    write_csv(generated["hate_predictions"], prediction_columns, hate_predictions)
    metadata = {
        "status": "PASS",
        "scope": "schema validation and prediction-template generation only",
        "rows": len(annotations), "model_name": model_name,
        "split": config["split"], "seed": config["seed"],
        "annotations": display_path(source), "annotations_sha256": sha256(source),
        "config": display_path(resolve(config_path)), "config_sha256": sha256(resolve(config_path)),
        "behavior_reference_sha256": sha256(generated["behavior_reference"]),
        "hate_reference_sha256": sha256(generated["hate_reference"]),
        "annotation_provenance_counts": dict(Counter(
            row["annotation_provenance"] for row in annotations
        )),
        "agreement_status": "NOT RUN; four independent annotation sets are required before adjudication",
        "test_status": "NOT RUN; no test data path is accepted",
        "command": command_line(),
    }
    write_json(generated["metadata"], metadata)
    return {
        "status": "PASS", "rows": len(annotations), "output": str(destination),
        "next": "Fill predicted_label in behavior_predictions.csv and hate_predictions.csv, then run evaluate.",
    }


def evaluate_run(run_dir: str | Path, config: dict, config_path: str | Path) -> dict:
    started = time.perf_counter()
    directory = resolve(run_dir)
    ensure_run_path(directory)
    prepare_path = directory / "prepare.json"
    prepare = json.loads(prepare_path.read_text(encoding="utf-8"))
    resolved_config = resolve(config_path)
    if prepare["config_sha256"] != sha256(resolved_config):
        raise ValueError("config SHA-256 differs from prepare.json")
    source = resolve(prepare["annotations"])
    if prepare["annotations_sha256"] != sha256(source):
        raise ValueError("annotations SHA-256 differs from prepare.json")
    behavior_reference = directory / "behavior_reference.csv"
    hate_reference = directory / "hate_reference.csv"
    if prepare["behavior_reference_sha256"] != sha256(behavior_reference):
        raise ValueError("Behavior reference SHA-256 differs from prepare.json")
    if prepare["hate_reference_sha256"] != sha256(hate_reference):
        raise ValueError("HATE reference SHA-256 differs from prepare.json")
    annotations = load_annotations(source, config["expected_rows"])
    behavior_predictions = directory / "behavior_predictions.csv"
    hate_predictions = directory / "hate_predictions.csv"
    metrics, false_positives = evaluate_pilot(
        annotations, behavior_predictions, behavior_reference,
        hate_predictions, hate_reference,
        config["expected_rows"], config["split"], config["seed"],
    )
    if metrics["behavior"]["model_name"] != prepare["model_name"]:
        raise ValueError("model_name differs from prepare.json")
    evaluation = directory / "eval"
    run_path = directory / "run.json"
    if evaluation.exists() or run_path.exists():
        raise FileExistsError("refusing to overwrite an existing pilot evaluation")
    evaluation.mkdir()
    write_metrics(evaluation / "behavior", metrics["behavior"])
    write_metrics(evaluation / "hate", metrics["hate"])
    write_csv(evaluation / "hard_normal_false_positives.csv", HARD_NORMAL_COLUMNS, false_positives)
    run = {
        "status": "PASS", "scope": "comment-level Behavior/HATE evaluation",
        "rows": config["expected_rows"], "model_name": prepare["model_name"],
        "split": config["split"], "seed": config["seed"],
        "command": command_line(), "config": display_path(resolved_config),
        "config_sha256": sha256(resolved_config),
        "annotations": display_path(source), "annotations_sha256": sha256(source),
        "predictions": {
            "behavior": display_path(behavior_predictions),
            "behavior_sha256": sha256(behavior_predictions),
            "hate": display_path(hate_predictions), "hate_sha256": sha256(hate_predictions),
        },
        "metrics": metrics,
        "agreement_status": "NOT RUN; this tool cannot infer four-annotator agreement from adjudicated labels",
        "structured_prediction_status": "Schema validated; Trigger/Context/Target/Basis span and relation metrics NOT RUN",
        "generation_status": "NOT RUN; user-supplied annotations only",
        "test_status": "NOT RUN; no test data path is accepted",
        "python": platform.python_version(), "seconds": round(time.perf_counter() - started, 3),
    }
    write_json(run_path, run)
    return {
        "status": "PASS", "rows": config["expected_rows"],
        "behavior_macro_f1": metrics["behavior"]["macro_f1"],
        "hate_recall": metrics["hate"]["hate_recall"],
        "hard_normal": metrics["hard_normal"], "output": str(directory),
    }


def _verify_vihsd(config: dict, manifest: dict, reference_path: Path) -> dict:
    expected = config["vihsd"]
    if manifest["source"]["hub_id"] != expected["source"]:
        raise ValueError("ViHSD source mismatch")
    if manifest["source"]["revision"] != expected["revision"]:
        raise ValueError("ViHSD revision mismatch")
    dev_manifest = manifest["official_files"]["dev"]
    dev_path = resolve(expected["dev"]["path"])
    if dev_path.as_posix() != resolve(dev_manifest["local_path"]).as_posix():
        raise ValueError("ViHSD config/manifest dev path mismatch")
    actual_hash = sha256(dev_path)
    if actual_hash != expected["dev"]["sha256"] or actual_hash != dev_manifest["sha256"]:
        raise ValueError("ViHSD dev SHA-256 mismatch")
    if dev_path.stat().st_size != expected["dev"]["bytes"] or dev_path.stat().st_size != dev_manifest["bytes"]:
        raise ValueError("ViHSD dev byte-size mismatch")
    with dev_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["free_text", "label_id"]:
            raise ValueError("ViHSD dev schema mismatch")
        raw_rows = list(reader)
    if len(raw_rows) != expected["rows"] or len(raw_rows) != dev_manifest["rows"]:
        raise ValueError("ViHSD dev row-count mismatch")
    labels = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
    references = read_csv(reference_path, REFERENCE_COLUMNS)
    if len(references) != len(raw_rows):
        raise ValueError("ViHSD reference/raw row-count mismatch")
    for index, (raw, reference) in enumerate(zip(raw_rows, references, strict=True)):
        expected_id = f"validation-{index:06d}"
        label_id = int(raw["label_id"])
        if label_id not in labels:
            raise ValueError("ViHSD dev contains an invalid label ID")
        if reference != {
            "example_id": expected_id, "gold_label": labels[label_id], "split": "validation"
        }:
            raise ValueError(f"ViHSD reference mismatch at {expected_id}")
    counts = {str(key): value for key, value in sorted(Counter(
        int(row["label_id"]) for row in raw_rows
    ).items())}
    if counts != dev_manifest["label_counts"]:
        raise ValueError("ViHSD dev label distribution mismatch")
    return {
        "path": display_path(dev_path), "rows": len(raw_rows), "sha256": actual_hash,
        "bytes": dev_path.stat().st_size, "label_counts": counts,
    }


def evaluate_vihsd_run(
    vihsd_run: str | Path,
    output: str | Path,
    config: dict,
    config_path: str | Path,
    manifest_path: str | Path,
) -> dict:
    started = time.perf_counter()
    source = resolve(vihsd_run)
    destination = resolve(output)
    ensure_run_path(source)
    ensure_new_directory(destination)
    resolved_config = resolve(config_path)
    resolved_manifest = resolve(manifest_path)
    manifest = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    reference = source / "reference.csv"
    predictions = source / "predictions.csv"
    dev_metadata = _verify_vihsd(config, manifest, reference)
    metrics = evaluate_vihsd_metrics(predictions, reference)
    prediction_rows = read_csv(predictions, PREDICTION_COLUMNS)
    models = {row["model_name"] for row in prediction_rows}
    seeds = {row["seed"] for row in prediction_rows}
    splits = {row["split"] for row in prediction_rows}
    if len(models) != 1 or len(seeds) != 1 or splits != {"validation"}:
        raise ValueError("ViHSD predictions must have one model, one seed and split=validation")
    if int(next(iter(seeds))) != config["seed"]:
        raise ValueError("ViHSD prediction seed differs from pilot config")
    destination.mkdir(parents=True, exist_ok=True)
    write_metrics(destination / "eval", metrics)
    run = {
        "status": "PASS", "scope": "saved-prediction evaluation on official ViHSD dev only",
        "model_name": next(iter(models)), "split": "validation", "seed": config["seed"],
        "dataset": config["vihsd"]["source"], "revision": config["vihsd"]["revision"],
        "command": command_line(), "config": display_path(resolved_config),
        "config_sha256": sha256(resolved_config), "manifest": display_path(resolved_manifest),
        "manifest_sha256": sha256(resolved_manifest), "dev_data": dev_metadata,
        "source_predictions": display_path(predictions), "predictions_sha256": sha256(predictions),
        "source_reference": display_path(reference), "reference_sha256": sha256(reference),
        "metrics": metrics, "leakage_warning": manifest["quality_audit"]["decision"],
        "training_status": "NOT RUN; existing saved predictions were evaluated without retraining",
        "test_status": "NOT RUN; test CSV was not loaded and no test path is accepted",
        "python": platform.python_version(), "seconds": round(time.perf_counter() - started, 3),
    }
    write_json(destination / "run.json", run)
    return {
        "status": "PASS", "rows": metrics["support"], "macro_f1": metrics["macro_f1"],
        "hate_recall": metrics["hate_recall"], "accuracy": metrics["accuracy"],
        "output": str(destination), "test_status": run["test_status"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("init", "prepare", "evaluate", "evaluate-vihsd"):
        subcommand = subcommands.add_parser(name)
        subcommand.add_argument("--config", default="configs/pilot.yaml")
        if name == "init":
            subcommand.add_argument("--output", required=True)
        elif name == "prepare":
            subcommand.add_argument("--annotations", required=True)
            subcommand.add_argument("--output", required=True)
            subcommand.add_argument("--model-name", required=True)
        elif name == "evaluate":
            subcommand.add_argument("--run-dir", required=True)
        else:
            subcommand.add_argument("--vihsd-run", required=True)
            subcommand.add_argument("--output", required=True)
            subcommand.add_argument("--manifest", default="artifacts/manifests/vihsd.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.config)
        if args.command == "init":
            result = init_template(args.output, config)
        elif args.command == "prepare":
            result = prepare_run(args.annotations, args.output, config, args.config, args.model_name)
        elif args.command == "evaluate":
            result = evaluate_run(args.run_dir, config, args.config)
        else:
            result = evaluate_vihsd_run(
                args.vihsd_run, args.output, config, args.config, args.manifest
            )
    except (ValueError, FileExistsError, KeyError, json.JSONDecodeError, csv.Error) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
