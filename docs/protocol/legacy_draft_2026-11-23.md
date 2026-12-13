# NLP-00 legacy draft (ViHSD-centered), superseded

Written 2026-11-23. **Superseded** by [research_protocol.md](research_protocol.md) (version 0.2-Draft, ViToxic-DualSense scope). Kept as a record of the earlier plan. Do not use it for current decisions.

## Research question

Does a classifier trained on the established Vietnamese hate-speech benchmark stay reliable on newer and linguistically altered Vietnamese social-media text, especially for the `HATE` class?

## Scope of the draft

- Primary benchmark: ViHSD with classes `CLEAN`, `OFFENSIVE`, `HATE`.
- Primary comparison: TF-IDF + Linear SVM, PhoBERT, ViSoBERT and ViHateT5.
- Primary metric: Macro-F1, with per-class precision, recall and F1, `HATE` recall, confusion matrix, accuracy and support.
- Benchmark reproduction, controlled robustness slices and the 2025-2026 temporal holdout stay separate. ViHOS span evaluation is not ViHSD document classification.
- Test and temporal data are never used for training, early stopping, threshold, model or prompt choice, or hyperparameter search.
- Error-analysis slices (body shaming, sarcasm, indirect abuse) are not new gold labels.

## Open decisions in the draft

| Item | State at the time | Needed evidence |
| --- | --- | --- |
| Official ViHSD URL | Proposed: https://huggingface.co/datasets/uitnlp/vihsd | Official card and repository |
| Source revision and checksum | OPEN | Exact revision and hash |
| License and access rights | OPEN | Source terms |
| Train/dev/test partitions | OPEN | Official source files |
| Column schema and unique IDs | OPEN | Audit of the real dataset |
| Integer ID to label mapping | OPEN | Official source; never inferred |
| Null, duplicate and leakage audit | OPEN | Audit report, no silent resplit |
| PhoBERT word segmentation | OPEN | Official checkpoint preprocessing |
| Primary seed | PROPOSED: 42 | Group sign-off |
| PhoBERT max sequence length | OPEN | Length audit and truncation statistics |

The machine-readable `data_manifest.json` stays beside local data (ignored by Git). Template: [../data/data_manifest.example.json](../data/data_manifest.example.json).

## Baselines in the draft

- SVM: train-only TF-IDF word (1,2) plus character `char_wb` (2,5), `LinearSVC`; compare `class_weight` None and `balanced` on dev only.
- PhoBERT: validate segmentation, tokenizer, checkpoint revision, label mapping and VRAM before full fine-tuning; select checkpoints on dev Macro-F1.

## Reconciliation of NLP-8 (2026-12-03)

Plane records NLP-8 as Done, but the repository has no accessible versioned group sign-off for the protocol. The discrepancy is recorded without inferring approval of unresolved parameters. The protocol stays DRAFT until the approved version and its evidence link are recovered. NLP-12 stays open (rights, revision, membership, label mapping, leakage). The offline audit in [../data/dataset_manifest.md](../data/dataset_manifest.md) supports structural checks only. No model performance is reported without saved run artifacts.
