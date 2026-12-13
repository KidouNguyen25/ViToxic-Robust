# Near-duplicate audit of ViHSD (NLP-12)

Date: 2026-12-03. Scope: official ViHSD only.

## Purpose

Check train, dev and test partitions for leakage that exact matching misses. The audit supports structural checks only and does not grant training approval.

## Method

- Deterministic cross-split character-trigram Jaccard matching over distinct normalized texts.
- A frequency-ordered prefix index and a length filter reduce the candidate search without discarding pairs that meet the similarity measure.
- Each distinct text pair is counted once per split pair. Exact duplicates, normalized duplicates and normalized-text label conflicts are counted separately.
- Threshold 0.8 is a provisional diagnostic value, not a semantic-equivalence decision.
- The posting-visit budget is 2,000,000 by default. The audit reports INCOMPLETE when the budget runs out.
- Texts shorter than three characters are covered by the exact and normalized checks.
- Source text, split assignments and labels are never changed. Only aggregate counts are exported.

Code: `scripts/audit_vihsd.py`. Tests: `tests/test_dataset_audit.py`. Usage: [dataset_manifest.md](dataset_manifest.md).

## Verification

- `python -m unittest discover -s tests -v` passed 18 of 18 tests (7 audit tests, 11 evaluator tests).
- The audit tests cover near-duplicate detection across splits, an exhausted budget, agreement between the prefix index and brute-force matching on deterministic fixtures, separate leakage status and normalized-label conflicts.
- This verification used synthetic fixtures only. No dataset was downloaded for it, and synthetic scores are not benchmark results.

## Status

NLP-12 is not complete. Still unverified: rights, pinned revision, official split membership, the row-level audit on the real data, semantic leakage, and runtime on the full authorized dataset.
