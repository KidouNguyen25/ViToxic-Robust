# Setup and reproduction

Purpose: set up the environment, run the checks and describe the evaluator input contract. No benchmark result is established by these steps. Training for the structured DualSense contracts of [NLP-00](../protocol/research_protocol.md) is documented in [../training/kaggle_training.md](../training/kaggle_training.md).

## Environment

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[model]"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m vitoxic_robust.cli --help
git diff --check
```

- Python 3.12 is the version the checks were last run with. The `model` extra adds torch, sentencepiece and transformers. Without it, the tests that need them are skipped.
- `git diff --check` does not inspect untracked files.
- `.gitignore` excludes data, artifacts, runs, checkpoints, virtual environments and common secret files.

## Evaluator input contract

Reference CSV: `example_id,gold_label,split`, exactly one row per example.

Prediction CSV: `example_id,gold_label,predicted_label,model_name,split,seed`, exactly one row per example. All rows in one file belong to one model, split and seed.

The `evaluate` command validates membership, labels and split/gold agreement. It writes `metrics.json` and `metrics.csv` to the chosen output directory (use the ignored `artifacts/`). It reports Macro-F1, per-class precision, recall and F1, HATE recall, accuracy, confusion matrix and support. Tests use synthetic fixtures; their scores are not ViHSD results.

## Record kept for every experiment

Source revision, dataset splits, license review, git commit SHA and dirty status, runtime and library versions, seed, model, checkpoint and tokenizer revisions, preprocessing version, command, duration, device and peak VRAM, logs, predictions and scores.

## Scaffold history

The repository started as a Python `src/` package with the evaluator, synthetic evaluation tests, configuration templates and contributor rules (`AGENTS.md`). On 2026-11-23 the setup commands above ran with Python 3.12.10 and 11 evaluator tests passed. The suite now holds 36 tests. This section records technical setup only; human work reports belong in `reports/`.
