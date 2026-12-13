from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import unicodedata

LABELS = {"CLEAN", "OFFENSIVE", "HATE"}
SPLITS = ("train", "validation", "test")


def label_key(value):
    if type(value) not in (int, str):
        raise ValueError("Label must be an integer or string")
    return json.dumps(value, ensure_ascii=False)


def near_duplicates(groups, *, budget=2000000):
    if type(budget) is not int or budget < 1:
        raise ValueError("Near-duplicate budget must be a positive integer")
    texts = sorted(groups)
    grams = [set(text[i:i+3] for i in range(len(text)-2)) for text in texts]
    frequency = Counter(g for tokens in grams for g in tokens)
    postings = defaultdict(list)
    pairs = list(itertools.combinations(SPLITS, 2))
    counts = {a + "__" + b: 0 for a, b in pairs}
    visits = comparisons = 0
    for i, tokens in enumerate(grams):
        if not tokens:
            continue
        prefix_size = len(tokens) - (4 * len(tokens) + 4) // 5 + 1
        prefix = sorted(tokens, key=lambda g: (frequency[g], g))[:prefix_size]
        seen = set()
        current = groups[texts[i]]
        for gram in prefix:
            for j in postings[gram]:
                if visits >= budget:
                    return {"status": "INCOMPLETE", "counts": counts,
                            "posting_visits": visits, "comparisons": comparisons,
                            "budget": budget, "threshold": 0.8}
                visits += 1
                if j in seen:
                    continue
                seen.add(j)
                other = groups[texts[j]]
                shared = [a + "__" + b for a, b in pairs
                          if (current[a] and other[b]) or (current[b] and other[a])]
                if not shared:
                    continue
                previous = grams[j]
                if 5 * min(len(tokens), len(previous)) < 4 * max(len(tokens), len(previous)):
                    continue
                comparisons += 1
                intersection = len(tokens & previous)
                union = len(tokens) + len(previous) - intersection
                if 5 * intersection >= 4 * union:
                    for pair in shared:
                        counts[pair] += 1
        for gram in prefix:
            postings[gram].append(i)
    return {"status": "COMPLETE", "counts": counts,
            "posting_visits": visits, "comparisons": comparisons,
            "budget": budget, "threshold": 0.8}


def audit(path, *, fields, label_map, split_map, expected_counts, near_budget=2000000):
    if set(fields) != {"id", "text", "label", "split"} or len(set(fields.values())) != 4:
        raise ValueError("Explicit distinct id, text, label and split fields required")
    if set(label_map.values()) != LABELS or len(label_map) != 3:
        raise ValueError("Explicit bijective three-class label map required")
    if set(split_map.values()) != set(SPLITS) or len(split_map) != 3:
        raise ValueError("Explicit bijective official split map required")
    if set(expected_counts) != set(SPLITS) or any(
        type(v) is not int or v <= 0 for v in expected_counts.values()
    ):
        raise ValueError("Positive expected counts required for all official splits")
    labels = {s: Counter({label: 0 for label in sorted(LABELS)}) for s in SPLITS}
    rows, invalid = Counter(), Counter()
    ids = set()
    exact = defaultdict(Counter)
    normalized = defaultdict(Counter)
    conflicts = defaultdict(set)
    normalized_conflicts = defaultdict(set)
    near_groups = defaultdict(Counter)
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for raw in f:
            digest.update(raw)
            try:
                record = json.loads(raw.decode("utf-8"))
                if not isinstance(record, dict):
                    raise ValueError()
            except (UnicodeError, ValueError):
                invalid["malformed_record"] += 1
                continue
            split_value = record.get(fields["split"])
            split = split_map.get(split_value) if isinstance(split_value, str) else None
            if split not in SPLITS:
                invalid["unknown_split"] += 1
                continue
            rows[split] += 1
            id_value = record.get(fields["id"])
            text = record.get(fields["text"])
            label = None
            try:
                label = label_map.get(label_key(record.get(fields["label"])))
            except ValueError:
                pass
            if label is None:
                invalid["unknown_label"] += 1
            else:
                labels[split][label] += 1
            if not isinstance(id_value, str) or not id_value.strip():
                invalid["invalid_id"] += 1
            elif id_value in ids:
                invalid["duplicate_id"] += 1
            else:
                ids.add(id_value)
            if not isinstance(text, str) or not text.strip():
                invalid["null_or_blank_text"] += 1
                continue
            key = hashlib.sha256(text.encode("utf-8")).digest()
            norm = " ".join(unicodedata.normalize("NFC", text).casefold().split())
            norm_key = hashlib.sha256(norm.encode("utf-8")).digest()
            exact[key][split] += 1
            normalized[norm_key][split] += 1
            near_groups[norm][split] += 1
            if label is not None:
                conflicts[key].add(label)
                normalized_conflicts[norm_key].add(label)
    def overlaps(groups):
        return {
            "within_split_excess_rows": {
                s: sum(max(c[s] - 1, 0) for c in groups.values()) for s in SPLITS
            },
            "cross_split_distinct_texts": {
                a + "__" + b: sum(c[a] > 0 and c[b] > 0 for c in groups.values())
                for a, b in itertools.combinations(SPLITS, 2)
            },
        }
    counts = {s: rows[s] for s in SPLITS}
    near = near_duplicates(near_groups, budget=near_budget)
    exact_report = overlaps(exact)
    norm_report = overlaps(normalized)
    leakage_found = any(norm_report["cross_split_distinct_texts"].values()) or any(near["counts"].values())
    leakage_status = ("DETECTED" if leakage_found else
                      "INCOMPLETE" if invalid or near["status"] != "COMPLETE" or counts != expected_counts else
                      "NO_MATCHES_AT_CONFIGURED_THRESHOLD")
    return {
        "schema_version": 2,
        "source_sha256": digest.hexdigest(),
        "fields": fields,
        "label_mapping": label_map,
        "split_mapping": split_map,
        "expected_counts": expected_counts,
        "row_counts": counts,
        "class_counts": {s: dict(labels[s]) for s in SPLITS},
        "invalid_counts": dict(sorted(invalid.items())),
        "exact_duplicates": exact_report,
        "normalized_duplicates": norm_report,
        "exact_text_conflicting_labels": sum(len(v) > 1 for v in conflicts.values()),
        "normalization": "NFC + casefold + whitespace collapse; audit only",
        "normalized_text_conflicting_labels": sum(len(v) > 1 for v in normalized_conflicts.values()),
        "near_duplicate_status": near["status"],
        "near_duplicates": near,
        "leakage_status": leakage_status,
        "structural_status": "PASS" if counts == expected_counts and not invalid else "FAIL",
        "rights_status": "NOT_VERIFIED_BY_TOOL",
        "official_membership_status": "NOT_VERIFIED_BY_TOOL",
        "training_approval": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.input.resolve(), args.config.resolve()}:
        parser.error("Output must not overwrite input/config")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    result = audit(args.input, **config)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Structural audit:", result["structural_status"])
    return 0 if result["structural_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())