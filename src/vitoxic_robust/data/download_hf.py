from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from tqdm import tqdm

try:
    from datasets import load_dataset
except ImportError:
    print("Error: 'datasets' library required. Install with: pip install datasets", file=sys.stderr)
    sys.exit(2)

RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

REQUEST_DELAY = 1.0


def save_jsonl(data: list[dict], filepath: Path) -> int:
    count = 0
    with filepath.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    return count


def download_vihsd() -> Path:
    print("Downloading ViHSD (uitnlp/vihsd)...")
    print("Note: Requires HF account with accepted access conditions on dataset card.")

    try:
        dataset = load_dataset("uitnlp/vihsd")
    except Exception as e:
        print(f"Failed to load ViHSD: {e}", file=sys.stderr)
        print("Ensure you have accepted the dataset terms on Hugging Face Hub.", file=sys.stderr)
        raise

    all_records = []
    for split_name, split_data in dataset.items():
        print(f"  Processing {split_name} split: {len(split_data)} samples")
        for idx, sample in enumerate(tqdm(split_data, desc=f"ViHSD {split_name}")):
            record = {
                "source": "vihsd",
                "split": split_name,
                "example_id": f"vihsd_{split_name}_{idx}",
                **sample,
            }
            all_records.append(record)

    output_path = RAW_DIR / "vihsd_raw.jsonl"
    count = save_jsonl(all_records, output_path)
    print(f"Saved {count} ViHSD records to {output_path}")
    return output_path


def download_hf_vn_datasets() -> list[Path]:
    vn_datasets = [
        ("uitnlp/vietnamese_students_feedback", "student_feedback"),
        ("sepidmnorozy/Vietnamese_sentiment", "sentiment"),
        ("minhtoan/vietnamese-comment-sentiment", "comment_sentiment"),
        ("phong02468/Vietnamese_newspaper_titles_sentimental_labeled", "news_titles_sentiment"),
        ("tiennv/vietnamese-news", "vietnews"),
        ("nguyenkhanh87/vietnamese-news-classification", "news_classification"),
        ("NamSyntax/vietnamese-news-classification", "news_classification2"),
        ("ura-hcmut/Vietnamese-Customer-Support-QA", "customer_support_qa"),
        ("hchautran/vietnamese-qa-segmented", "qa_segmented"),
        ("HoangVuSnape/Vietnamese_Banking_QA", "banking_qa"),
        ("hiuman/vietnamese_classification", "classification"),
        ("Cerberose/vietnamese-classification-dataset", "classification2"),
        ("ShynBui/Vietnamese-toxic-classification", "toxic_classification"),
        ("thach124/Vietnamese-toxic-classification", "toxic_classification2"),
        ("quannguyen204/vietnamese-safety-classification-dataset", "safety_classification"),
        ("uitnlp/vigoemotions", "emotions"),
        ("uitnlp/vihsd", "vihsd"),
    ]

    output_paths = []

    for dataset_id, short_name in vn_datasets:
        if short_name == "vihsd":
            continue

        print(f"\nDownloading {dataset_id}...")
        try:
            dataset = load_dataset(dataset_id)
        except Exception as e:
            print(f"  Warning: Failed to load {dataset_id}: {e}", file=sys.stderr)
            continue

        all_records = []
        for split_name, split_data in dataset.items():
            print(f"  Processing {split_name} split: {len(split_data)} samples")
            for idx, sample in enumerate(tqdm(split_data, desc=f"{short_name} {split_name}")):
                record = {
                    "source": short_name,
                    "dataset_id": dataset_id,
                    "split": split_name,
                    "example_id": f"{short_name}_{split_name}_{idx}",
                    **sample,
                }
                all_records.append(record)

        if not all_records:
            print(f"  No records for {dataset_id}, skipping")
            continue

        output_path = RAW_DIR / f"hf_vn_{short_name}.jsonl"
        count = save_jsonl(all_records, output_path)
        print(f"Saved {count} records to {output_path}")
        output_paths.append(output_path)

        time.sleep(REQUEST_DELAY)

    return output_paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Download raw HF datasets for ViToxic-Robust")
    parser.add_argument("--vihsd-only", action="store_true", help="Only download ViHSD")
    parser.add_argument("--vn-only", action="store_true", help="Only download VN datasets (skip ViHSD)")
    args = parser.parse_args()

    if not args.vn_only:
        try:
            download_vihsd()
        except Exception as e:
            print(f"ViHSD download failed: {e}", file=sys.stderr)
            if args.vihsd_only:
                return 1

    if not args.vihsd_only:
        try:
            download_hf_vn_datasets()
        except Exception as e:
            print(f"VN datasets download failed: {e}", file=sys.stderr)
            return 1

    print("\nAll downloads complete. Raw files in data/raw/")
    return 0


if __name__ == "__main__":
    sys.exit(main())