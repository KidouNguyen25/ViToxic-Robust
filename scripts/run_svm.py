from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy
import scipy
import sklearn
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from vitoxic_robust.evaluation.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
PREDICTION_COLUMNS = [
    "example_id", "gold_label", "predicted_label", "model_name", "split", "seed"
]
EXPECTED_LABELS = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
EXPECTED_SPLITS = {"train": "train", "dev": "validation", "test": "test"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else ROOT / value


def load_split(config: dict, manifest: dict, split: str) -> tuple[list[str], list[int], dict]:
    file_config = config["data"]["files"][split]
    file_manifest = manifest["official_files"][split]
    path = resolve(file_config["path"])
    if path.as_posix() != resolve(file_manifest["local_path"]).as_posix():
        raise ValueError(f"{split}: config/manifest path mismatch")

    actual_sha = sha256(path)
    if actual_sha != file_config["sha256"] or actual_sha != file_manifest["sha256"]:
        raise ValueError(f"{split}: SHA-256 mismatch")
    if path.stat().st_size != file_manifest["bytes"]:
        raise ValueError(f"{split}: byte-size mismatch")

    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != manifest["schema"]["columns"]:
            raise ValueError(f"{split}: unexpected schema {reader.fieldnames!r}")
        rows = list(reader)

    if len(rows) != file_config["rows"] or len(rows) != file_manifest["rows"]:
        raise ValueError(f"{split}: row-count mismatch")
    text_column = config["data"]["text_column"]
    label_column = config["data"]["label_column"]
    labels = [int(row[label_column]) for row in rows]
    if any(label not in EXPECTED_LABELS for label in labels):
        raise ValueError(f"{split}: invalid label ID")
    texts = [row[text_column] or "" for row in rows]
    blank_count = sum(not row[text_column] or not row[text_column].strip() for row in rows)
    if blank_count != file_manifest.get("null_or_blank_text_rows", 0):
        raise ValueError(f"{split}: blank-text count mismatch")

    counts = {str(key): value for key, value in sorted(Counter(labels).items())}
    if counts != file_manifest["label_counts"]:
        raise ValueError(f"{split}: label distribution mismatch")
    metadata = {
        "path": file_config["path"], "rows": len(rows), "bytes": path.stat().st_size,
        "sha256": actual_sha, "label_counts": counts, "null_or_blank_text_rows": blank_count,
    }
    return texts, labels, metadata


def build_model(config: dict, weight: str | None) -> Pipeline:
    features = config["features"]
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(
                ngram_range=tuple(features["word_ngram_range"]),
                lowercase=features["lowercase"],
            )),
            ("char", TfidfVectorizer(
                analyzer=features["char_analyzer"],
                ngram_range=tuple(features["char_ngram_range"]),
                lowercase=features["lowercase"],
            )),
        ])),
        ("classifier", LinearSVC(
            class_weight=weight, random_state=config["seed"]
        )),
    ])


def write_predictions(path: Path, gold: list[int], predicted: list[int], labels: dict[int, str],
                      model_name: str, split: str, seed: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(PREDICTION_COLUMNS)
        for index, (gold_id, predicted_id) in enumerate(zip(gold, predicted, strict=True)):
            writer.writerow([
                f"validation-{index:06d}", labels[gold_id], labels[int(predicted_id)],
                model_name, split, seed,
            ])


def write_metrics(output: Path, metrics: dict) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["label", "precision", "recall", "f1", "support"])
        writer.writeheader()
        for label in metrics["labels"]:
            writer.writerow({"label": label, **metrics["per_class"][label]})


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/svm.yaml")
    parser.add_argument("--manifest", default="artifacts/manifests/vihsd.json")
    parser.add_argument("--output", default="artifacts/runs/svm_dev_seed42")
    args = parser.parse_args()
    started = time.perf_counter()

    config_path = resolve(args.config)
    manifest_path = resolve(args.manifest)
    output = resolve(args.output)
    if ROOT / "artifacts" not in output.parents:
        raise ValueError("output must be inside the project's artifacts directory")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty run directory: {output}")

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = {int(key): value for key, value in config["data"]["label_id_mapping"].items()}
    if labels != EXPECTED_LABELS or manifest["schema"]["label_id_mapping"] != {
        str(key): value for key, value in EXPECTED_LABELS.items()
    }:
        raise ValueError("label mapping differs from the verified official mapping")
    if config["data"]["split_mapping"] != EXPECTED_SPLITS or manifest["split_mapping"] != EXPECTED_SPLITS:
        raise ValueError("split mapping differs from the verified official mapping")
    if config["data"]["source"] != manifest["source"]["hub_id"]:
        raise ValueError("dataset source mismatch")
    if config["data"]["revision"] != manifest["source"]["revision"]:
        raise ValueError("dataset revision mismatch")
    if set(config["data"]["files"]) != {"train", "dev"}:
        raise ValueError("training config must expose only train and dev file paths")
    if config["model"] != "tfidf_linear_svm" or config["classifier"]["type"] != "LinearSVC":
        raise ValueError("unexpected model configuration")

    x_train, y_train, train_metadata = load_split(config, manifest, "train")
    x_dev, y_dev, dev_metadata = load_split(config, manifest, "dev")
    output.mkdir(parents=True, exist_ok=True)
    candidates_dir = output / "candidates"
    candidates_dir.mkdir(exist_ok=False)

    reference_path = output / "reference.csv"
    with reference_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["example_id", "gold_label", "split"])
        for index, label_id in enumerate(y_dev):
            writer.writerow([f"validation-{index:06d}", labels[label_id], "validation"])

    candidate_results = {}
    best = None
    for weight in config["classifier"]["class_weight_options"]:
        key = "none" if weight is None else str(weight)
        candidate_path = candidates_dir / f"{key}.csv"
        model = build_model(config, weight).fit(x_train, y_train)
        predicted = model.predict(x_dev).tolist()
        write_predictions(
            candidate_path, y_dev, predicted, labels, config["model"], "validation", config["seed"]
        )
        metrics = evaluate(candidate_path, reference_path)
        candidate_results[key] = metrics
        if best is None or metrics["macro_f1"] > best[0]:
            best = (metrics["macro_f1"], weight, key, predicted)

    _, selected_weight, selected_key, selected_predicted = best
    predictions_path = output / "predictions.csv"
    write_predictions(
        predictions_path, y_dev, selected_predicted, labels,
        config["model"], "validation", config["seed"],
    )
    final_metrics = evaluate(predictions_path, reference_path)
    write_metrics(output / "eval", final_metrics)

    status = git_output("status", "--porcelain")
    run = {
        "status": "PASS",
        "model": config["model"],
        "seed": config["seed"],
        "dataset": config["data"]["source"],
        "revision": config["data"]["revision"],
        "command": subprocess.list2cmdline([sys.executable, *sys.argv]),
        "config": str(config_path.relative_to(ROOT)).replace("\\", "/"),
        "config_sha256": sha256(config_path),
        "data_manifest": str(manifest_path.relative_to(ROOT)).replace("\\", "/"),
        "data_manifest_sha256": sha256(manifest_path),
        "data_files": {"train": train_metadata, "dev": dev_metadata},
        "feature_fit_split": "train",
        "selection_and_evaluation_split": "validation",
        "test_status": "NOT RUN; test CSV was not loaded",
        "preprocessing": "raw text; null/blank text retained as empty string; lowercase from config",
        "features": config["features"],
        "dev_metrics_by_class_weight": candidate_results,
        "selected_class_weight": selected_weight,
        "selection_rule": "highest dev macro_f1; config order breaks ties",
        "selected_candidate": selected_key,
        "metrics": final_metrics,
        "leakage_warning": manifest["quality_audit"]["decision"],
        "python": platform.python_version(),
        "versions": {
            "scikit-learn": sklearn.__version__, "PyYAML": yaml.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__,
        },
        "git_revision": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(status),
        "seconds": round(time.perf_counter() - started, 3),
    }
    (output / "run.json").write_text(
        json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": "PASS",
        "selected_class_weight": selected_weight,
        "dev_macro_f1_by_class_weight": {
            key: value["macro_f1"] for key, value in candidate_results.items()
        },
        "macro_f1": final_metrics["macro_f1"],
        "hate_recall": final_metrics["hate_recall"],
        "accuracy": final_metrics["accuracy"],
        "support": final_metrics["support"],
        "test_status": run["test_status"],
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
