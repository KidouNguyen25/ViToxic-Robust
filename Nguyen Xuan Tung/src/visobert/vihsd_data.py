"""UIT-ViHSD ingestion, audit, manifest generation, and PyTorch dataset helpers.

Follows ViToxic-Robust scientific integrity rules:
- Preserves raw text and official train/dev/test splits without silent resplitting.
- Generates deterministic example_ids and frozen reference CSVs compatible with
  `vitoxic_robust.cli evaluate`.
- Audits schema, SHA-256 checksums, class distribution, empty rows, duplicates,
  cross-split leakage, and train/dev-only sequence lengths (never using test for
  hyperparameter or max_length selection).
- Never fabricates licensing or access approval flags in data_manifest.json.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any, Sequence
import zipfile

from vitoxic_robust.data.schema import LABELS
from src.visobert.tokenizer import (
    ARCHITECTURAL_MAX_LENGTH,
    NativeViSoBERTTokenizer,
)


VIHSD_SPLITS = ("train", "dev", "test")
VIHSD_EXPECTED_SPLIT_COUNTS = {"train": 24048, "dev": 2672, "test": 6680}
VIHSD_REQUIRED_COLUMNS = ("free_text", "label_id")

# Verified against Luu et al. (2021) IEA/AIE and Nguyen et al. (2023) EMNLP Footnote 16
# (train split: CLEAN=19,886, OFFENSIVE=1,606, HATE=2,556).
VIHSD_LABEL_ID_TO_STR: dict[int, str] = {
    0: "CLEAN",
    1: "OFFENSIVE",
    2: "HATE",
}
VIHSD_STR_TO_LABEL_ID: dict[str, int] = {
    label: idx for idx, label in VIHSD_LABEL_ID_TO_STR.items()
}

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ViHSDExample:
    """Single raw UIT-ViHSD row with deterministic example_id."""

    example_id: str
    free_text: str
    label_id: int
    gold_label: str
    split: str
    source_row_index: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_for_leakage_audit(text: str) -> str:
    """Audit-only text normalization (never applied to model inputs)."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _is_macos_junk(member_name: str) -> bool:
    normalized = member_name.replace("\\", "/")
    parts = normalized.split("/")
    return "__MACOSX" in parts or any(part.startswith("._") for part in parts)


def extract_vihsd_from_zip(
    zip_path: str | Path,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Extract train.csv, dev.csv, test.csv from a direct or nested ViHSD zip archive.

    Supports both:
    - direct zip containing train.csv / dev.csv / test.csv
    - official GitHub zip (vihsd-main.zip containing vihsd-main/data/vihsd.zip)
    """
    src_zip = Path(zip_path)
    if not src_zip.is_file():
        raise FileNotFoundError(f"ViHSD zip archive not found: {src_zip}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: dict[str, Path] = {}
    member_sources: dict[str, str] = {}

    def _extract_from_zipfile(zf: zipfile.ZipFile, prefix: str) -> None:
        for info in zf.infolist():
            if info.is_dir() or _is_macos_junk(info.filename):
                continue
            base = Path(info.filename).name.lower()
            if base in {"train.csv", "dev.csv", "test.csv"} and base not in extracted:
                if info.flag_bits & 0x1:
                    raise ValueError(f"Encrypted zip entry cannot be read: {info.filename}")
                target = out_dir / base
                if target.exists() and not overwrite:
                    extracted[base] = target
                    member_sources[base] = f"{prefix}{info.filename} (existing preserved)"
                else:
                    target.write_bytes(zf.read(info.filename))
                    extracted[base] = target
                    member_sources[base] = f"{prefix}{info.filename}"

    with zipfile.ZipFile(src_zip, "r") as outer_zf:
        _extract_from_zipfile(outer_zf, "")
        if len(extracted) < 3:
            for info in outer_zf.infolist():
                if info.is_dir() or _is_macos_junk(info.filename):
                    continue
                if info.filename.lower().endswith(".zip"):
                    nested_bytes = outer_zf.read(info.filename)
                    with zipfile.ZipFile(io.BytesIO(nested_bytes), "r") as inner_zf:
                        _extract_from_zipfile(inner_zf, f"{info.filename}::")

    missing = [f"{s}.csv" for s in VIHSD_SPLITS if f"{s}.csv" not in extracted]
    if missing:
        raise ValueError(
            f"Archive {src_zip} did not contain required ViHSD splits: {missing}"
        )

    return {
        "source_type": "local_zip_archive",
        "source_archive_name": src_zip.name,
        "source_archive_sha256": sha256_file(src_zip),
        "extracted_members": member_sources,
        "files": {split: str(extracted[f"{split}.csv"]) for split in VIHSD_SPLITS},
    }


def download_vihsd_from_hf(
    output_dir: str | Path,
    *,
    repo_id: str = "uitnlp/vihsd",
    revision: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Download gated uitnlp/vihsd CSV files using an authenticated HF token."""
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    info = api.dataset_info(repo_id=repo_id, revision=revision)
    resolved_sha = info.sha

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    for split in VIHSD_SPLITS:
        filename = f"{split}.csv"
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=filename,
                revision=resolved_sha,
                token=token,
            )
        )
        dest = out_dir / filename
        dest.write_bytes(cached.read_bytes())
        files[split] = str(dest)

    return {
        "source_type": "huggingface_dataset_hub",
        "repo_id": repo_id,
        "revision": resolved_sha,
        "gated": getattr(info, "gated", None),
        "files": files,
    }


def load_vihsd_split(
    csv_path: str | Path,
    split: str,
    *,
    id_prefix: str = "vihsd",
) -> list[ViHSDExample]:
    """Load one official ViHSD split CSV while preserving raw free_text verbatim."""
    if split not in VIHSD_SPLITS:
        raise ValueError(f"Unsupported ViHSD split {split!r}; expected one of {VIHSD_SPLITS}")

    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"ViHSD split CSV not found: {path}")

    examples: list[ViHSDExample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        missing = [col for col in VIHSD_REQUIRED_COLUMNS if col not in fieldnames]
        if missing:
            raise ValueError(
                f"{path}: missing required columns {missing}; found {fieldnames}"
            )

        for row_idx, row in enumerate(reader):
            raw_text = row["free_text"]
            if raw_text is None:
                raw_text = ""
            raw_label = (row["label_id"] or "").strip()
            try:
                label_id = int(raw_label)
            except ValueError as exc:
                raise ValueError(
                    f"{path}: row {row_idx + 2} has non-integer label_id {raw_label!r}"
                ) from exc
            if label_id not in VIHSD_LABEL_ID_TO_STR:
                raise ValueError(
                    f"{path}: row {row_idx + 2} has unexpected label_id {label_id}"
                )
            gold_label = VIHSD_LABEL_ID_TO_STR[label_id]
            examples.append(
                ViHSDExample(
                    example_id=f"{id_prefix}_{split}_{row_idx:05d}",
                    free_text=raw_text,
                    label_id=label_id,
                    gold_label=gold_label,
                    split=split,
                    source_row_index=row_idx,
                )
            )
    return examples


def write_reference_csv(examples: Sequence[ViHSDExample], output_path: str | Path) -> Path:
    """Write a frozen reference CSV compatible with `vitoxic_robust.cli evaluate`."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["example_id", "gold_label", "split"])
        for ex in examples:
            writer.writerow([ex.example_id, ex.gold_label, ex.split])
    return path


def _percentile(sorted_values: list[int], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    frac = pos - low
    return sorted_values[low] * (1.0 - frac) + sorted_values[high] * frac


def _token_length_stats(
    examples: Sequence[ViHSDExample],
    tokenizer: NativeViSoBERTTokenizer,
) -> dict[str, Any]:
    """Compute token length and truncation statistics (train/dev only)."""
    total_lengths: list[int] = []
    for ex in examples:
        # Include <s> and </s> (+2) to reflect full input length.
        content_len = len(tokenizer.tokenize(ex.free_text))
        total_lengths.append(content_len + 2)

    sorted_lens = sorted(total_lengths)
    n = len(sorted_lens)
    truncation_rates = {}
    for limit in (128, 256, ARCHITECTURAL_MAX_LENGTH):
        over = sum(1 for length in sorted_lens if length > limit)
        truncation_rates[str(limit)] = {
            "count": over,
            "ratio": round(over / n, 6) if n else 0.0,
        }

    return {
        "count": n,
        "min": sorted_lens[0] if n else 0,
        "p50": round(_percentile(sorted_lens, 0.50), 2),
        "p90": round(_percentile(sorted_lens, 0.90), 2),
        "p95": round(_percentile(sorted_lens, 0.95), 2),
        "p99": round(_percentile(sorted_lens, 0.99), 2),
        "max": sorted_lens[-1] if n else 0,
        "mean": round(sum(sorted_lens) / n, 2) if n else 0.0,
        "truncation": truncation_rates,
    }


def audit_vihsd_dataset(
    data_dir: str | Path,
    *,
    manifest_output: str | Path | None = None,
    audit_output: str | Path | None = None,
    write_references: bool = True,
    tokenizer: NativeViSoBERTTokenizer | None = None,
    source_info: dict[str, Any] | None = None,
    license_and_terms_reviewed: bool = False,
    access_approved: bool = False,
) -> dict[str, Any]:
    """Audit official ViHSD CSVs and write frozen reference CSVs + data_manifest.json."""
    root = Path(data_dir)
    split_examples: dict[str, list[ViHSDExample]] = {}
    file_hashes: dict[str, str] = {}
    split_summaries: dict[str, Any] = {}

    for split in VIHSD_SPLITS:
        csv_path = root / f"{split}.csv"
        file_hashes[split] = sha256_file(csv_path)
        examples = load_vihsd_split(csv_path, split)
        split_examples[split] = examples

        label_counts = Counter(ex.gold_label for ex in examples)
        empty_rows = [
            {
                "example_id": ex.example_id,
                "source_row_index": ex.source_row_index,
                "label_id": ex.label_id,
                "gold_label": ex.gold_label,
            }
            for ex in examples
            if not ex.free_text.strip()
        ]
        exact_text_counts = Counter(ex.free_text for ex in examples)
        norm_text_counts = Counter(_normalize_for_leakage_audit(ex.free_text) for ex in examples)

        split_summaries[split] = {
            "rows": len(examples),
            "expected_rows": VIHSD_EXPECTED_SPLIT_COUNTS[split],
            "matches_expected_rows": len(examples) == VIHSD_EXPECTED_SPLIT_COUNTS[split],
            "sha256": file_hashes[split],
            "label_distribution": {
                label: {
                    "count": label_counts[label],
                    "ratio": round(label_counts[label] / len(examples), 6) if examples else 0.0,
                }
                for label in LABELS
            },
            "empty_or_whitespace_text_count": len(empty_rows),
            "empty_or_whitespace_rows": empty_rows,
            "unique_exact_texts": len(exact_text_counts),
            "within_split_exact_duplicate_rows": sum(c - 1 for c in exact_text_counts.values() if c > 1),
            "unique_normalized_texts": len(norm_text_counts),
            "within_split_normalized_duplicate_rows": sum(
                c - 1 for c in norm_text_counts.values() if c > 1
            ),
        }

    # Cross-split overlap / leakage audit (report-only; never silently resplit!)
    exact_by_split: dict[str, dict[str, set[str]]] = {}
    norm_by_split: dict[str, dict[str, set[str]]] = {}
    for split, examples in split_examples.items():
        e_map: dict[str, set[str]] = defaultdict(set)
        n_map: dict[str, set[str]] = defaultdict(set)
        for ex in examples:
            if ex.free_text.strip():
                e_map[ex.free_text].add(ex.gold_label)
                n_map[_normalize_for_leakage_audit(ex.free_text)].add(ex.gold_label)
        exact_by_split[split] = dict(e_map)
        norm_by_split[split] = dict(n_map)

    leakage_pairs: dict[str, Any] = {}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        exact_shared = set(exact_by_split[a]) & set(exact_by_split[b])
        norm_shared = set(norm_by_split[a]) & set(norm_by_split[b])
        exact_label_conflicts = sum(
            1 for txt in exact_shared if exact_by_split[a][txt] != exact_by_split[b][txt]
        )
        b_exact_rows = sum(1 for ex in split_examples[b] if ex.free_text in exact_shared)
        b_norm_rows = sum(
            1
            for ex in split_examples[b]
            if _normalize_for_leakage_audit(ex.free_text) in norm_shared
        )
        leakage_pairs[f"{a}_vs_{b}"] = {
            "shared_unique_exact_texts": len(exact_shared),
            "shared_unique_normalized_texts": len(norm_shared),
            "exact_label_conflicts": exact_label_conflicts,
            f"affected_rows_in_{b}_exact": b_exact_rows,
            f"affected_rows_in_{b}_normalized": b_norm_rows,
        }

    # Train and dev token-length audit ONLY (test is strictly excluded from tuning audits)
    token_length_audit: dict[str, Any] | None = None
    if tokenizer is not None:
        token_length_audit = {
            "note": "Computed on train and dev ONLY; test split is excluded from length auditing.",
            "tokenizer": tokenizer.metadata(),
            "train": _token_length_stats(split_examples["train"], tokenizer),
            "dev": _token_length_stats(split_examples["dev"], tokenizer),
        }

    reference_files: dict[str, str] = {}
    if write_references:
        for split in ("dev", "test"):
            ref_path = write_reference_csv(
                split_examples[split],
                root / f"reference_{split}.csv",
            )
            reference_files[split] = str(ref_path)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    train_dist = split_summaries["train"]["label_distribution"]
    matches_paper_counts = (
        all(split_summaries[s]["matches_expected_rows"] for s in VIHSD_SPLITS)
        and train_dist["CLEAN"]["count"] == 19886
        and train_dist["OFFENSIVE"]["count"] == 1606
        and train_dist["HATE"]["count"] == 2556
    )

    manifest = {
        "status": (
            "VERIFIED_STRUCTURAL_AUDIT_PENDING_GOVERNANCE_SIGNOFF"
            if not (license_and_terms_reviewed and access_approved)
            else "AUDITED_AND_APPROVED"
        ),
        "source_url": "https://huggingface.co/datasets/uitnlp/vihsd",
        "official_repository": "https://github.com/sonlam1102/vihsd",
        "source_provenance": source_info or {"source_type": "local_csv_directory"},
        "revision": (source_info or {}).get("revision"),
        "downloaded_at_utc": now_utc,
        "license_and_terms_reviewed": bool(license_and_terms_reviewed),
        "access_approved": bool(access_approved),
        "schema": {
            "columns": list(VIHSD_REQUIRED_COLUMNS),
            "encoding": "utf-8-sig",
            "deterministic_example_id_format": "vihsd_{split}_{row_index:05d}",
        },
        "label_id_mapping": {
            str(k): v for k, v in VIHSD_LABEL_ID_TO_STR.items()
        },
        "label_mapping_verification": {
            "matches_luu2021_and_visobert_emnlp2023_footnote16": matches_paper_counts,
            "reference": "Luu et al. (2021) IEA/AIE; Nguyen et al. (2023) EMNLP Footnote 16",
        },
        "official_splits": {
            split: {
                "rows": split_summaries[split]["rows"],
                "sha256": split_summaries[split]["sha256"],
                "label_counts": {
                    label: split_summaries[split]["label_distribution"][label]["count"]
                    for label in LABELS
                },
                "empty_text_rows": split_summaries[split]["empty_or_whitespace_text_count"],
            }
            for split in VIHSD_SPLITS
        },
        "preprocessing": {
            "policy": "raw_text_no_word_segmentation",
            "note": (
                "Matches ViSoBERT EMNLP 2023 Section 4.1: keep raw social media text, "
                "emoji, teencode, casing, and diacritics untouched."
            ),
        },
        "duplicates_report": {
            split: {
                "within_split_exact_duplicate_rows": split_summaries[split][
                    "within_split_exact_duplicate_rows"
                ],
                "within_split_normalized_duplicate_rows": split_summaries[split][
                    "within_split_normalized_duplicate_rows"
                ],
            }
            for split in VIHSD_SPLITS
        },
        "leakage_report": leakage_pairs,
        "frozen_reference_files": {
            split: Path(path).name for split, path in reference_files.items()
        },
        "limitations": [
            "Structural audit does not substitute for NLP-12 legal/license governance sign-off.",
            "Official train/dev/test splits are preserved verbatim without deduplication or resplitting.",
            "Raw comments and local absolute paths are omitted from version-controlled files.",
        ],
    }

    full_audit = {
        "audited_at_utc": now_utc,
        "manifest": manifest,
        "splits": split_summaries,
        "cross_split_leakage": leakage_pairs,
        "token_length_audit_train_dev_only": token_length_audit,
        "reference_files": reference_files,
    }

    if manifest_output is not None:
        m_path = Path(manifest_output)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if audit_output is not None:
        a_path = Path(audit_output)
        a_path.parent.mkdir(parents=True, exist_ok=True)
        a_path.write_text(
            json.dumps(full_audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return full_audit


def filter_train_empty_examples(
    examples: Sequence[ViHSDExample],
    policy: str,
) -> tuple[list[ViHSDExample], int]:
    """Apply explicit empty-text policy on the TRAIN split only.

    Policies:
      - 'keep_empty': retain all rows (encodes empty string as <s></s>).
      - 'drop_train_only': remove whitespace-only rows from training only.
    Dev and test splits are NEVER filtered so evaluation matches frozen references.
    """
    if policy == "keep_empty":
        return list(examples), 0
    if policy == "drop_train_only":
        kept = [ex for ex in examples if ex.free_text.strip()]
        return kept, len(examples) - len(kept)
    raise ValueError(
        f"Unsupported empty_text_policy {policy!r}; use 'keep_empty' or 'drop_train_only'."
    )


class ViHSDTorchDataset:
    """Lightweight PyTorch-compatible dataset preserving ViHSDExample metadata."""

    def __init__(self, examples: Sequence[ViHSDExample]) -> None:
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> ViHSDExample:
        return self.examples[index]


class ViSoBERTBatchCollator:
    """Dynamic-padding collator using NativeViSoBERTTokenizer."""

    def __init__(
        self,
        tokenizer: NativeViSoBERTTokenizer,
        *,
        max_length: int = 128,
        pad_to_max_length: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.pad_to_max_length = pad_to_max_length

    def __call__(self, batch: Sequence[ViHSDExample]) -> dict[str, Any]:
        import torch

        texts = [ex.free_text for ex in batch]
        encoded = self.tokenizer.encode_batch(
            texts,
            max_length=self.max_length,
            pad_to_max_length=self.pad_to_max_length,
        )
        encoded["labels"] = torch.tensor([ex.label_id for ex in batch], dtype=torch.long)
        encoded["example_ids"] = [ex.example_id for ex in batch]
        encoded["gold_labels"] = [ex.gold_label for ex in batch]
        return encoded
