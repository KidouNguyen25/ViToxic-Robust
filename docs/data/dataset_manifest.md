# Dataset manifest checklist

**Not audited yet.** Copy `data_manifest.example.json` to a local `data/data_manifest.json` after obtaining access. Do not track raw dataset files or the local manifest containing potentially sensitive paths.

Required before any real benchmark:
1. Confirm source card, access conditions, licence, revision and exact downloaded artifacts.
2. Record schema, encoding, class names and **verified** label ID mapping.
3. Verify official train/dev/test split membership; compute class distribution, nulls and duplicates, including cross-split near duplicates.
4. Preserve raw text and example IDs; explain any preprocessing without silently changing the benchmark.
5. Record limitations and audit owner decision. Mark UNKNOWN/BLOCKED where provenance or permission is unclear.

The manifest template intentionally contains `null` values for unverified dataset facts.

## Offline structural audit (NLP-12)

Use only a locally authorized UTF-8 JSONL export from a recorded source revision. The script makes no network requests and never writes raw text, row identifiers or per-text hashes. Verify the original split artifacts and export procedure first. Supply a local JSON configuration with four keys:

- `fields`: mapping of id/text/label/split to actual column names.
- `label_map`: explicit mapping of JSON-encoded scalar label values to CLEAN/OFFENSIVE/HATE (e.g. numeric keys use their JSON representation; string keys include JSON quotes). Verify from the source rather than assuming IDs.
- `split_map`: mapping of actual split names to train/validation/test.
- `expected_counts`: independently verified positive row counts per official split.

```bash
python scripts/audit_vihsd.py data/raw/vihsd_raw.jsonl --config data/audit_config.json --output data/vihsd_audit.json
```

Inspect aggregate class counts, null/invalid records, duplicate IDs, exact and NFC/casefold/whitespace-normalized text overlaps, conflicting labels, and file SHA-256. Normalization is for diagnostics only. Schema v2 additionally reports cross-split pairs of distinct normalized texts with character-trigram set Jaccard similarity >= 0.8, using a deterministic frequency-ordered prefix index. Texts shorter than three characters are covered by exact/normalized checks only. The optional `near_budget` configuration defaults to 2,000,000 posting visits; an exhausted budget produces `INCOMPLETE`, with partial counts rather than a negative finding. `leakage_status` is `DETECTED`, `INCOMPLETE`, or `NO_MATCHES_AT_CONFIGURED_THRESHOLD`; a structural PASS alone is not a leakage clearance. The threshold is a provisional audit diagnostic, not a locked semantic-equivalence criterion. Review matches and assess semantic leakage separately. A structural PASS does not confirm official membership, permission, absence of leakage, or training approval. Review overlaps without resplitting. Keep input/config/output under ignored local data; do not commit them without checking their contents. Record rights, license, source revision and official split membership independently in the manifest.
