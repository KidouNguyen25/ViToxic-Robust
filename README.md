# ViToxic-Robust

INT3406 project on detecting toxic speech in Vietnamese online comments. The goal is to predict what a comment does (profanity, attack or harm), who or what it is aimed at, and which words carry the toxicity, and to check how well that holds up on newer and deliberately altered text.

**Status (2026-12-16):** the repository has the evaluation utilities, the DualSense-FS and DualSense-PT models, a tokenizer with raw-text alignment, a 10k training set, GPU training scripts and reproductions of three papers (ViHOS, ViSoBERT, ViHateT5). The DualSense runs train on silver and synthetic labels, so their numbers are not benchmark results. The project report is [reports/latex/main.pdf](reports/latex/main.pdf).

## What the project covers

- **Model:** ViToxic-DualSense. DualSense-FS trains from scratch (character CNN plus a Transformer over subwords, fused, with prediction heads). DualSense-PT swaps in a pretrained ViSoBERT encoder.
- **Output:** zero or more events per comment, each with a behavior (PROFANITY, ATTACK or HARM), a trigger span, a context span and a target with its basis. NORMAL means no event. HATE is derived from identity-based attacks and harm.
- **Data:** external datasets (ViHSD, ViHOS) with their official splits, plus the project's own 10k set. ViHSD keeps its CLEAN, OFFENSIVE and HATE labels for benchmark reproduction.
- **Evaluation:** Macro-F1 first, then per-class precision, recall and F1, HATE recall, support, confusion matrix and accuracy. Benchmark, robustness and temporal scores are reported separately.
- **Baselines under consideration:** TF-IDF with a linear SVM, PhoBERT, ViSoBERT and ViHateT5.

The protocol is in [docs/protocol/research_protocol.md](docs/protocol/research_protocol.md), and all other documents are listed in [docs/README.md](docs/README.md).

## Setup

Python 3.10 or newer. From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe -m vitoxic_robust.cli --help
```

The base install has no machine-learning libraries. The `model` extra adds torch, sentencepiece and transformers.

## Evaluation CLI

```powershell
python -m vitoxic_robust.cli evaluate --predictions path\to\predictions.csv --reference path\to\reference.csv --output artifacts\runs\local_check
```

The reference CSV has `example_id,gold_label,split`. The predictions CSV has `example_id,gold_label,predicted_label,model_name,split,seed`. Both files must hold the same unique IDs, gold labels and splits. The command rejects incomplete or inconsistent files and writes `metrics.json` and `metrics.csv`. It evaluates the three-class ViHSD task only; it does not read the event schema or compare several models.

## Layout

- `configs/`: YAML configs for the DualSense runs and the TF-IDF SVM baseline.
- `src/vitoxic_robust/`: the package (evaluation, CLI, DualSense model, tokenizer, data utilities).
- `scripts/`: dataset building, auditing, the SVM baseline and GPU packaging.
- `repro/`: reproductions of ViHOS, ViSoBERT and ViHateT5; `repro/solo/` holds the independent reruns.
- `docs/`: protocol, data, training and setup notes.
- `reports/latex/`: the project report (Vietnamese), LaTeX source and PDF.
- `data/`, `runs/`, `artifacts/`: local data, run outputs and results. Git ignores them.

## Rule for evaluation data

Frozen evaluation sets are for evaluation only. Do not use them to fit tokenizers, tune models or prompts, pick checkpoints or change data-cleaning decisions.
