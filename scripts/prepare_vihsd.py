import csv
import json
from pathlib import Path

SRC = Path("data/raw/vihsd")
LABELS = {0: "CLEAN", 1: "OFFENSIVE", 2: "HATE"}
SPLITS = {"train": "train", "dev": "validation", "test": "test"}


def main():
    counts = {}
    with open("data/raw/vihsd_raw.jsonl", "w", encoding="utf-8", newline="\n") as raw, \
         open("data/vihsd_reference.csv", "w", encoding="utf-8", newline="") as ref:
        writer = csv.writer(ref)
        writer.writerow(["example_id", "gold_label", "split"])
        for name, split in SPLITS.items():
            with (SRC / f"{name}.csv").open(encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            counts[split] = len(rows)
            for i, row in enumerate(rows):
                example_id = f"{split}-{i:06d}"
                label = int(row["label_id"])
                raw.write(json.dumps({"id": example_id, "text": row["free_text"] or None,
                                      "label": label, "split": name}, ensure_ascii=False) + "\n")
                writer.writerow([example_id, LABELS[label], split])
    Path("data/audit_config.json").write_text(json.dumps({
        "fields": {"id": "id", "text": "text", "label": "label", "split": "split"},
        "label_map": {"0": "CLEAN", "1": "OFFENSIVE", "2": "HATE"},
        "split_map": {"train": "train", "dev": "validation", "test": "test"},
        "expected_counts": counts,
    }, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
