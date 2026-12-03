# ViToxic-Robust

**INT3406 — Vietnamese Toxic Speech Detection Robustness**

ViToxic-Robust studies structured, evidence-grounded detection of toxic speech in Vietnamese online comments, including multiple events, target–basis relations, and linguistic and temporal robustness.

**Implementation status (2026-12-03):** the repository contains a research scaffold and Foundation data/evaluation utilities. The proposed DualSense model, structured evaluation and training pipeline have not yet been implemented or experimentally validated.

## Research scope

- **Proposed model:** ViToxic-DualSense. DualSense-FS is the primary randomly initialized variant; DualSense-PT is the later pretrained comparator. Initial architecture B combines a lightweight character encoder, a subword Transformer, basic fusion and prediction heads.
- **Structured output:** zero or more events with PROFANITY, ATTACK or HARM; NORMAL denotes no event. Predict Trigger, Context, Target State and Target–Basis links, and derive HATE from link-level evidence.
- **Data:** ViToxic-Live Suite (Core, Robustness, Temporal); external Foundation datasets (ViHSD, ViHOS, ViTHSD) are subject to verified usage rights.
- **Training:** progressive stages P0–P4; ACGF and EDSP are experimental enhancements, not prerequisites for the initial baseline.
- **Evaluation:** event, span, relation, classification, robustness, temporal and efficiency metrics, with capability-aware comparisons.
- **Foundation benchmarking:** TF-IDF/Linear SVM, PhoBERT, ViSoBERT and ViHateT5 remain comparator candidates. ViHSD retains its official CLEAN/OFFENSIVE/HATE labels; these are not the Core taxonomy.

See [NLP-00 protocol](docs/research_protocol.md), [implementation plan](docs/implementation_plan.md), [reproduction guide](docs/reproduction.md) and [technical initialization notes](docs/initialization_notes.md). The protocol is a repository synchronization of the group draft, not evidence of research completion.

**Documentation language:** Write repository documentation in English. Keep technical identifiers, commands, and original research data unchanged.

## Setup

Prerequisite: Python **3.10+**. From repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m vitoxic_robust.cli --help
```

The base install has **no heavy ML libraries**. Future optional baseline dependencies can be added when data and training requirements are validated.

## Foundation evaluation CLI (scaffold)

```powershell
python -m vitoxic_robust.cli evaluate --predictions path\to\predictions.csv --reference path\to\reference.csv --output artifacts\runs\local_check
```

Reference CSV: `example_id,gold_label,split`. Predictions CSV: `example_id,gold_label,predicted_label,model_name,split,seed`. The evaluator requires **the same unique IDs, gold labels and split membership** in both inputs; it rejects incomplete or inconsistent files and writes `metrics.json` and `metrics.csv`. The existing contract is limited to Foundation three-class evaluation; it does not support the DualSense event schema, cross-model aggregation or robustness slices.

## Repository layout

- `configs/`: planned Foundation SVM/PhoBERT/evaluation YAML templates; no working model-training commands yet.
- `src/vitoxic_robust/`: source package; Foundation evaluation, CLI and data-collection utilities.
- `tests/`: synthetic unit/regression tests. No real benchmark data.
- `docs/`: research protocol, data-manifest template, plan, reproduction instructions and technical initialization notes.
- `reports/`: reserved for progress/work reports from Toàn and other human team members about the work they actually performed. Do not store AI/agent activity reports here.
- `artifacts/`, `data/`: local-only outputs and raw datasets; ignored by Git.

## Milestones

Protocol and governance → Pilot annotation → Alpha dataset → DualSense baseline P0/P1 → Beta dataset → P2/P3 → P4 → ablation → independent evaluation → research reporting. See the implementation plan for deliverables. Existing legacy task assignments require reconciliation with the new scope; no board changes are implied.

**Scientific rule:** reserve frozen evaluation sets for evaluation; do not use them to fit tokenizers, tune models or prompts, select checkpoints, or modify data-cleaning decisions.
