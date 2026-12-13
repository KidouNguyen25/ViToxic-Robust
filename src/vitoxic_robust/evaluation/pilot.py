from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

BEHAVIOR_LABELS = ("NORMAL", "PROFANITY", "ATTACK", "HARM")
EVENT_LABELS = BEHAVIOR_LABELS[1:]
HATE_LABELS = ("TRUE", "UNKNOWN", "FALSE")
BEHAVIOR_PRIORITY = {label: index for index, label in enumerate(BEHAVIOR_LABELS)}
HATE_PRIORITY = {"FALSE": 0, "UNKNOWN": 1, "TRUE": 2}
PREDICTION_COLUMNS = [
    "example_id", "gold_label", "predicted_label", "model_name", "split", "seed"
]
REFERENCE_COLUMNS = ["example_id", "gold_label", "split"]
PASSPORT_FIELDS = (
    "sample_id", "source_type", "collection_timestamp", "license_status",
    "training_allowed", "redistribution_allowed", "external_ai_allowed",
    "anonymization_status", "risk_level", "annotation_provenance",
    "retention_until", "dataset_version", "lifecycle_status",
)
ANNOTATION_COLUMNS = [
    "example_id", "text", "behavior", "hate", "hard_normal", "events_json",
    *PASSPORT_FIELDS,
]
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path: str | Path, columns: list[str]) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != columns:
            raise ValueError(f"{path}: expected columns {columns!r}, got {reader.fieldnames!r}")
        rows = list(reader)
    if any(None in row for row in rows):
        raise ValueError(f"{path}: row has more values than the header")
    return rows


def write_csv(path: str | Path, columns: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value: str, location: str) -> bool:
    normalized = value.strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"{location}: expected true or false")
    return normalized == "true"


def _validate_span(span: dict, text: str, location: str) -> None:
    if not isinstance(span, dict):
        raise ValueError(f"{location}: expected a span object")
    for field in ("text", "start", "end", "source", "source_id"):
        if field not in span:
            raise ValueError(f"{location}: missing {field}")
    if not isinstance(span["text"], str) or not span["text"]:
        raise ValueError(f"{location}: span text must be non-empty")
    if any(isinstance(span[field], bool) or not isinstance(span[field], int)
           for field in ("start", "end")):
        raise ValueError(f"{location}: start/end must be integers")
    if span["start"] < 0 or span["end"] <= span["start"]:
        raise ValueError(f"{location}: invalid character offsets")
    if span["source"] not in {"SELF", "PARENT", "THREAD"}:
        raise ValueError(f"{location}: invalid span source")
    if not isinstance(span["source_id"], str) or not span["source_id"].strip():
        raise ValueError(f"{location}: source_id is required")
    if span["source"] == "SELF":
        if span["end"] > len(text) or text[span["start"]:span["end"]] != span["text"]:
            raise ValueError(f"{location}: SELF span does not match the comment text")


def _validate_event(event: dict, text: str, location: str) -> list[str]:
    if not isinstance(event, dict):
        raise ValueError(f"{location}: expected an event object")
    for field in ("event_id", "behavior", "trigger_context_pairs", "target_basis_links"):
        if field not in event:
            raise ValueError(f"{location}: missing {field}")
    if not isinstance(event["event_id"], str) or not event["event_id"].strip():
        raise ValueError(f"{location}: event_id must be non-empty")
    behavior = event["behavior"]
    if behavior not in EVENT_LABELS:
        raise ValueError(f"{location}: invalid event behavior")
    pairs = event["trigger_context_pairs"]
    links = event["target_basis_links"]
    if not isinstance(pairs, list) or not isinstance(links, list):
        raise ValueError(f"{location}: trigger_context_pairs/target_basis_links must be lists")
    for index, pair in enumerate(pairs):
        pair_location = f"{location}.trigger_context_pairs[{index}]"
        if not isinstance(pair, dict) or "trigger" not in pair or "context" not in pair:
            raise ValueError(f"{pair_location}: trigger and context are required")
        if pair["trigger"] is not None:
            _validate_span(pair["trigger"], text, f"{pair_location}.trigger")
        _validate_span(pair["context"], text, f"{pair_location}.context")

    link_hate = []
    for index, link in enumerate(links):
        link_location = f"{location}.target_basis_links[{index}]"
        if not isinstance(link, dict):
            raise ValueError(f"{link_location}: expected a link object")
        required = (
            "target_state", "target_span", "evidence_source", "source_id",
            "basis_type", "basis_span", "hate_evidence",
        )
        for field in required:
            if field not in link:
                raise ValueError(f"{link_location}: missing {field}")
        state = link["target_state"]
        if state not in {"EXPLICIT", "IMPLICIT", "NO_TARGET", "UNKNOWN"}:
            raise ValueError(f"{link_location}: invalid target_state")
        target_span = link["target_span"]
        if state == "EXPLICIT":
            if target_span is None:
                raise ValueError(f"{link_location}: EXPLICIT requires target_span")
            _validate_span(target_span, text, f"{link_location}.target_span")
            if target_span["source"] != "SELF":
                raise ValueError(f"{link_location}: EXPLICIT target must be a SELF span")
        elif target_span is not None:
            raise ValueError(f"{link_location}: non-EXPLICIT target_span must be null")
        if link["evidence_source"] not in {"SELF", "PARENT", "THREAD", "NONE"}:
            raise ValueError(f"{link_location}: invalid evidence_source")
        if link["evidence_source"] == "NONE":
            if link["source_id"] not in {None, ""}:
                raise ValueError(f"{link_location}: NONE requires an empty source_id")
        elif not isinstance(link["source_id"], str) or not link["source_id"].strip():
            raise ValueError(f"{link_location}: source_id is required")
        if link["basis_type"] not in {"NON_IDENTITY", "IDENTITY_BASED"}:
            raise ValueError(f"{link_location}: invalid basis_type")
        _validate_span(link["basis_span"], text, f"{link_location}.basis_span")
        evidence = link["hate_evidence"]
        if evidence not in HATE_LABELS:
            raise ValueError(f"{link_location}: invalid hate_evidence")
        eligible = behavior in {"ATTACK", "HARM"} and link["basis_type"] == "IDENTITY_BASED"
        if not eligible and evidence != "FALSE":
            raise ValueError(f"{link_location}: HATE evidence requires ATTACK/HARM + IDENTITY_BASED")
        link_hate.append(evidence if eligible else "FALSE")
    return link_hate


def validate_annotations(rows: list[dict[str, str]], expected_rows: int = 100) -> list[dict]:
    if len(rows) != expected_rows:
        raise ValueError(f"pilot requires exactly {expected_rows} rows, got {len(rows)}")
    normalized = []
    seen_ids = set()
    for index, row in enumerate(rows):
        location = f"row[{index}]"
        example_id = row["example_id"]
        if not ID_PATTERN.fullmatch(example_id):
            raise ValueError(f"{location}: invalid example_id")
        if example_id in seen_ids:
            raise ValueError(f"{location}: duplicate example_id {example_id}")
        seen_ids.add(example_id)
        if not row["text"].strip():
            raise ValueError(f"{location}: text must be non-empty")
        if row["sample_id"] != example_id:
            raise ValueError(f"{location}: sample_id must equal example_id")
        for field in PASSPORT_FIELDS:
            if not row[field] or not row[field].strip():
                raise ValueError(f"{location}: Data Passport field {field} is required")
        for field in ("training_allowed", "redistribution_allowed", "external_ai_allowed"):
            parse_bool(row[field], f"{location}.{field}")
        if row["risk_level"] not in {"L0", "L1", "L2", "L3"}:
            raise ValueError(f"{location}: risk_level must be L0/L1/L2/L3")
        behavior = row["behavior"]
        hate = row["hate"]
        if behavior not in BEHAVIOR_LABELS:
            raise ValueError(f"{location}: invalid behavior")
        if hate not in HATE_LABELS:
            raise ValueError(f"{location}: invalid hate")
        hard_normal = parse_bool(row["hard_normal"], f"{location}.hard_normal")
        if hard_normal and behavior != "NORMAL":
            raise ValueError(f"{location}: hard_normal=true requires behavior=NORMAL")
        try:
            events = json.loads(row["events_json"])
        except json.JSONDecodeError as error:
            raise ValueError(f"{location}: invalid events_json: {error.msg}") from error
        if not isinstance(events, list):
            raise ValueError(f"{location}: events_json must contain a list")
        event_ids = [event.get("event_id") for event in events if isinstance(event, dict)]
        if len(event_ids) != len(set(event_ids)):
            raise ValueError(f"{location}: duplicate event_id")
        link_hate = []
        for event_index, event in enumerate(events):
            link_hate.extend(_validate_event(event, row["text"], f"{location}.events[{event_index}]"))
        event_behaviors = [event["behavior"] for event in events]
        derived_behavior = max(
            event_behaviors, key=BEHAVIOR_PRIORITY.__getitem__, default="NORMAL"
        )
        derived_hate = max(link_hate, key=HATE_PRIORITY.__getitem__, default="FALSE")
        if behavior != derived_behavior:
            raise ValueError(f"{location}: behavior {behavior} != event aggregate {derived_behavior}")
        if hate != derived_hate:
            raise ValueError(f"{location}: hate {hate} != link aggregate {derived_hate}")
        normalized.append({
            **row, "hard_normal": hard_normal, "events": events,
            "training_allowed": parse_bool(row["training_allowed"], location),
            "redistribution_allowed": parse_bool(row["redistribution_allowed"], location),
            "external_ai_allowed": parse_bool(row["external_ai_allowed"], location),
        })
    return normalized


def load_annotations(path: str | Path, expected_rows: int = 100) -> list[dict]:
    return validate_annotations(read_csv(path, ANNOTATION_COLUMNS), expected_rows)


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def evaluate_classification(
    predictions_path: str | Path,
    reference_path: str | Path,
    labels: tuple[str, ...],
) -> tuple[dict, list[dict[str, str]]]:
    references = read_csv(reference_path, REFERENCE_COLUMNS)
    predictions = read_csv(predictions_path, PREDICTION_COLUMNS)
    if not references:
        raise ValueError("reference is empty")
    reference_by_id = {}
    for row in references:
        if row["example_id"] in reference_by_id:
            raise ValueError(f"duplicate reference example_id: {row['example_id']}")
        if row["gold_label"] not in labels:
            raise ValueError(f"invalid reference gold_label: {row['gold_label']}")
        reference_by_id[row["example_id"]] = row
    prediction_by_id = {}
    for row in predictions:
        if row["example_id"] in prediction_by_id:
            raise ValueError(f"duplicate prediction example_id: {row['example_id']}")
        prediction_by_id[row["example_id"]] = row
    if set(prediction_by_id) != set(reference_by_id):
        missing = sorted(set(reference_by_id) - set(prediction_by_id))
        extra = sorted(set(prediction_by_id) - set(reference_by_id))
        raise ValueError(f"example_id mismatch; missing={missing[:5]}, extra={extra[:5]}")
    ordered = [prediction_by_id[example_id] for example_id in reference_by_id]
    models = {row["model_name"] for row in ordered}
    splits = {row["split"] for row in ordered}
    seeds = {row["seed"] for row in ordered}
    reference_splits = {row["split"] for row in references}
    if len(models) != 1 or not next(iter(models)).strip():
        raise ValueError("predictions must contain one non-empty model_name")
    if len(splits) != 1 or splits != reference_splits:
        raise ValueError("prediction/reference split mismatch")
    if len(seeds) != 1:
        raise ValueError("predictions mix multiple seeds")
    try:
        seed = int(next(iter(seeds)))
    except ValueError as error:
        raise ValueError("seed must be an integer") from error

    per_class = {}
    confusion = [[0 for _ in labels] for _ in labels]
    for prediction in ordered:
        example_id = prediction["example_id"]
        reference = reference_by_id[example_id]
        gold = prediction["gold_label"]
        predicted = prediction["predicted_label"]
        if gold not in labels:
            raise ValueError(f"{example_id}: invalid gold_label {gold}")
        if predicted not in labels:
            raise ValueError(f"{example_id}: invalid predicted_label {predicted}")
        if gold != reference["gold_label"]:
            raise ValueError(f"{example_id}: gold_label differs from reference")
        confusion[labels.index(gold)][labels.index(predicted)] += 1
    for index, label in enumerate(labels):
        true_positive = confusion[index][index]
        false_positive = sum(confusion[other][index] for other in range(len(labels)) if other != index)
        false_negative = sum(confusion[index][other] for other in range(len(labels)) if other != index)
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        per_class[label] = {
            "precision": precision, "recall": recall,
            "f1": _safe_divide(2 * precision * recall, precision + recall) if precision + recall else 0.0,
            "support": sum(confusion[index]),
        }
    correct = sum(confusion[index][index] for index in range(len(labels)))
    metrics = {
        "labels": list(labels), "model_name": next(iter(models)),
        "split": next(iter(splits)), "seed": seed, "support": len(references),
        "accuracy": _safe_divide(correct, len(references)),
        "macro_f1": sum(item["f1"] for item in per_class.values()) / len(labels),
        "per_class": per_class, "confusion_matrix": confusion,
    }
    return metrics, ordered


def _hate_binary(ordered: list[dict[str, str]]) -> dict:
    tp = fp = fn = tn = excluded_gold_unknown = predicted_unknown = 0
    for row in ordered:
        gold = row["gold_label"]
        predicted = row["predicted_label"]
        if gold == "UNKNOWN":
            excluded_gold_unknown += 1
            continue
        if predicted == "UNKNOWN":
            predicted_unknown += 1
        positive = predicted == "TRUE"
        if gold == "TRUE" and positive:
            tp += 1
        elif gold == "TRUE":
            fn += 1
        elif positive:
            fp += 1
        else:
            tn += 1
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    return {
        "positive_label": "TRUE", "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "f1": _safe_divide(2 * precision * recall, precision + recall) if precision + recall else 0.0,
        "support": tp + fp + fn + tn,
        "excluded_gold_unknown": excluded_gold_unknown,
        "predicted_unknown_as_non_true": predicted_unknown,
        "policy": "Exclude gold UNKNOWN; predicted TRUE is positive, predicted UNKNOWN/FALSE is non-TRUE.",
    }


def evaluate_pilot(
    annotations: list[dict],
    behavior_predictions: str | Path,
    behavior_reference: str | Path,
    hate_predictions: str | Path,
    hate_reference: str | Path,
    expected_rows: int,
    expected_split: str,
    expected_seed: int,
) -> tuple[dict, list[dict]]:
    behavior, behavior_rows = evaluate_classification(
        behavior_predictions, behavior_reference, BEHAVIOR_LABELS
    )
    hate, hate_rows = evaluate_classification(hate_predictions, hate_reference, HATE_LABELS)
    if behavior["support"] != expected_rows or hate["support"] != expected_rows:
        raise ValueError(f"pilot evaluation requires exactly {expected_rows} rows per task")
    for metrics in (behavior, hate):
        if metrics["split"] != expected_split:
            raise ValueError(f"pilot split must be {expected_split}")
        if metrics["seed"] != expected_seed:
            raise ValueError(f"pilot seed must be {expected_seed}")
    identity = (behavior["model_name"], behavior["split"], behavior["seed"])
    if identity != (hate["model_name"], hate["split"], hate["seed"]):
        raise ValueError("Behavior/HATE predictions must share model_name, split and seed")
    hate_by_id = {row["example_id"]: row for row in hate_rows}
    annotation_by_id = {row["example_id"]: row for row in annotations}
    if set(annotation_by_id) != set(hate_by_id) or len(annotation_by_id) != len(annotations):
        raise ValueError("annotation/prediction example_id mismatch")

    false_positives = []
    hard_support = 0
    for behavior_row in behavior_rows:
        example_id = behavior_row["example_id"]
        annotation = annotation_by_id[example_id]
        hate_row = hate_by_id[example_id]
        if annotation["behavior"] != behavior_row["gold_label"] or annotation["hate"] != hate_row["gold_label"]:
            raise ValueError(f"{example_id}: annotation/reference label mismatch")
        if not annotation["hard_normal"]:
            continue
        hard_support += 1
        behavior_fp = behavior_row["predicted_label"] != "NORMAL"
        hate_fp = hate_row["predicted_label"] == "TRUE"
        if behavior_fp or hate_fp:
            false_positives.append({
                "example_id": example_id,
                "gold_behavior": behavior_row["gold_label"],
                "predicted_behavior": behavior_row["predicted_label"],
                "gold_hate": hate_row["gold_label"],
                "predicted_hate": hate_row["predicted_label"],
                "behavior_false_positive": behavior_fp,
                "hate_true_false_positive": hate_fp,
                "model_name": behavior_row["model_name"],
                "split": behavior_row["split"], "seed": behavior_row["seed"],
            })
    behavior_fp_count = sum(row["behavior_false_positive"] for row in false_positives)
    hate_fp_count = sum(row["hate_true_false_positive"] for row in false_positives)
    hate["hate_recall"] = hate["per_class"]["TRUE"]["recall"]
    hate["binary_true_vs_non_true"] = _hate_binary(hate_rows)
    summary = {
        "behavior": behavior, "hate": hate,
        "hard_normal": {
            "support": hard_support,
            "behavior_false_positives": behavior_fp_count,
            "behavior_false_positive_rate": (
                behavior_fp_count / hard_support if hard_support else None
            ),
            "hate_true_false_positives": hate_fp_count,
            "hate_true_false_positive_rate": hate_fp_count / hard_support if hard_support else None,
            "definition": "Gold Behavior=NORMAL and hard_normal=true; Behavior FP is any non-NORMAL prediction; HATE FP is predicted TRUE.",
        },
    }
    return summary, false_positives


def write_metrics(output: str | Path, metrics: dict) -> None:
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(
        destination / "metrics.csv",
        ["label", "precision", "recall", "f1", "support"],
        [{"label": label, **metrics["per_class"][label]} for label in metrics["labels"]],
    )
