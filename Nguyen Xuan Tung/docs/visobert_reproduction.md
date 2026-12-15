# ViSoBERT Reproduction Guide on UIT-ViHSD

This document covers the `vitoxic_robust.adapters.visobert` adapter for reproducing **ViSoBERT** (`uitnlp/visobert`, Nguyen et al., EMNLP 2023) on the official three-class **UIT-ViHSD** Foundation benchmark (`CLEAN`, `OFFENSIVE`, `HATE`).

> **Scope and separation:** This adapter targets Foundation external benchmark reproduction only. It does not overwrite sibling baselines (SVM/PhoBERT) or modify `vitoxic_robust.evaluation.metrics` / `vitoxic_robust.cli`. All outputs are written under Git-ignored `data/` and `artifacts/`. Never mix `[GROUP RESULT]`, `[SMOKE TEST]`, and `[LITERATURE]` numbers.

---

## 1. Critical Tokenizer Compatibility Safeguard (`transformers >= 5`)

In `transformers >= 5`, `AutoTokenizer.from_pretrained("uitnlp/visobert")` (even with `use_fast=False`) forces a Rust `Unigram` backend on `sentencepiece.bpe.model` even though the file is **SentencePiece BPE** (`TrainerSpec.model_type = 2`). It also leaves `model_max_length` unbounded because the HF repo has no `tokenizer_config.json`.

This adapter prevents silent degradation via `NativeViSoBERTTokenizer` (`src/vitoxic_robust/adapters/visobert/tokenizer.py`):

- Runs `sentencepiece.SentencePieceProcessor` directly and verifies `TrainerSpec.model_type == 2` (BPE).
- Replicates the exact Fairseq/XLM-R ID mapping of `transformers==4.20.0`: `<s>=0`, `<pad>=1`, `</s>=2`, `<unk>=3`, normal pieces `spm_id + 1` (`4..15000`), `<mask>=15001` (`vocab_size=15002`).
- Enforces an explicit `max_length <= 512` bound (default `128` per paper Section 4.1).
- Preserves raw Vietnamese social media text (no word segmentation, keeps emojis, teencode, casing, and diacritics).

---

## 2. Paper Protocol vs. Adapter Configuration

| Setting | EMNLP 2023 Paper (Sec. 4.1) | Adapter Default (`configs/visobert.yaml`) |
| :--- | :--- | :--- |
| Checkpoint | `uitnlp/visobert` | `uitnlp/visobert` @ `80164d176be1df83c1c6ded102ae222efa10d6fb` |
| Framework | `simpletransformers==0.63.11` | Native PyTorch + `XLMRobertaForSequenceClassification` + `NativeViSoBERTTokenizer` |
| Preprocessing | Raw text (no word segmentation) | Raw text (`raw_text_no_word_segmentation`) |
| Max sequence length | `128` | `128` |
| Optimizer | `AdamW (lr=2e-5, eps=1e-8)` | `AdamW (lr=2e-5, eps=1e-8, betas=(0.9, 0.999), weight_decay=0.0)` |
| Scheduler / Clipping | Linear warmup (`0.06`) & decay, `max_grad_norm=1.0` | Linear warmup (`0.06`) & decay, `max_grad_norm=1.0` |
| Effective batch size | `40` | `40` (adjustable via `--batch-size` + `--grad-accum`) |
| Epochs | `10` (best checkpoint on dev) | `10` (checkpoint selected strictly on dev `macro_f1`) |
| Random seed | Not published | Explicit (`42` default; `--seeds` for multi-seed mean ± std) |

**Literature reference (`[LITERATURE]` — Nguyen et al., EMNLP 2023, Table 4, raw text):**
- Test Accuracy = `88.51%`, Weighted F1 = `88.31%`, Macro F1 = `68.77%` (Table 7 prints `68.74%`).
- Because the paper did not publish its random seed and used `simpletransformers==0.63.11`, always report framework, seed, and exact hyperparameters alongside group results.

---

## 3. Step-by-Step Commands

### 3.1 Environment Setup (Windows PowerShell)

```powershell
cd path\to\ViToxic-Robust
python -m pip install -e . --no-deps
python -m pip install -r requirements-visobert.txt
python -m unittest discover -s tests -v
```

*(On Linux/Colab/Kaggle GPU, install CUDA-enabled `torch` first if not already preinstalled, then `pip install -e . --no-deps` and `pip install -r requirements-visobert.txt`.)*

### 3.2 Step 1 — Ingest and Audit Official ViHSD Splits

Option A — from a local official archive (`vihsd-main.zip` or `vihsd.zip`):

```powershell
python -m vitoxic_robust.adapters.visobert audit-vihsd `
  --from-zip "C:\path\to\vihsd-main.zip" `
  --data-dir data/vihsd `
  --manifest-output data/data_manifest.json `
  --audit-output data/vihsd/audit_report.json
```

Option B — from gated Hugging Face `uitnlp/vihsd` (requires accepted dataset terms and `HF_TOKEN`):

```powershell
$env:HF_TOKEN = "hf_..."
python -m vitoxic_robust.adapters.visobert audit-vihsd `
  --from-hf `
  --data-dir data/vihsd `
  --manifest-output data/data_manifest.json `
  --audit-output data/vihsd/audit_report.json
```

This creates:
- `data/vihsd/{train,dev,test}.csv` (raw untouched copies)
- `data/vihsd/reference_dev.csv` and `data/vihsd/reference_test.csv` (frozen references for `vitoxic_robust.cli evaluate`)
- `data/data_manifest.json` and `data/vihsd/audit_report.json` (hashes, label counts, empty rows, within-split duplicates, cross-split leakage, and train/dev-only token lengths)

### 3.3 Step 2 — Fast CPU Pipeline Smoke Test (Verification Only)

Runs 1 epoch on a tiny stratified subset (`24 train / 12 dev / 12 test`) to verify forward/backward passes, checkpoint save/reload, prediction CSV export, and official `vitoxic_robust.cli evaluate` compliance. Outputs are explicitly marked `SMOKE_TEST_NOT_BENCHMARK`:

```powershell
python -m vitoxic_robust.adapters.visobert train `
  --config configs/visobert.yaml `
  --data-dir data/vihsd `
  --output-dir artifacts/runs/visobert_vihsd_smoke `
  --device cpu `
  --smoke-test
```

### 3.4 Step 3 — Full Reproduction on GPU (Colab / Kaggle / CUDA Server)

**One-click Colab / Kaggle GPU Notebook:** open [notebooks/visobert_vihsd_gpu_reproduction.ipynb](../notebooks/visobert_vihsd_gpu_reproduction.ipynb) on Google Colab (T4 GPU) or Kaggle (T4/P100 GPU). It executes the exact CLI commands below (no duplicated training logic), verifies all unit tests, audits ViHSD, runs 10 epochs with `fp16` (~15–25 minutes on T4), independently validates predictions via `vitoxic_robust.cli evaluate`, plots learning curves, and exports artifacts.

Or run directly from the shell with exact paper effective batch size (`40`), `max_length=128`, `10` epochs:

```bash
python -m vitoxic_robust.adapters.visobert train \
  --config configs/visobert.yaml \
  --data-dir data/vihsd \
  --output-dir artifacts/runs/visobert_vihsd_seed42 \
  --seed 42 \
  --device cuda \
  --precision fp16 \
  --batch-size 40 \
  --grad-accum 1 \
  --epochs 10
```

If GPU VRAM is constrained (e.g., 8–12 GB), keep the exact effective batch size of `40` with gradient accumulation (`--batch-size 20 --grad-accum 2` or `--batch-size 8 --grad-accum 5`).

For multi-seed evaluation (recommended by `NLP-00` protocol for variance reporting):

```bash
python -m vitoxic_robust.adapters.visobert train \
  --config configs/visobert.yaml \
  --data-dir data/vihsd \
  --output-dir artifacts/runs/visobert_vihsd_multiseed \
  --seeds 42 123 2024 \
  --device cuda \
  --precision fp16
```

### 3.5 Step 4 — Independent Verification with Official `vitoxic_robust.cli`

Every run saves `predictions_dev.csv` and `predictions_test.csv` matching the shared contract (`example_id,gold_label,predicted_label,model_name,split,seed`). You can independently re-verify any run with the core repository CLI:

```powershell
python -m vitoxic_robust.cli evaluate `
  --predictions artifacts/runs/visobert_vihsd_seed42/predictions_test.csv `
  --reference data/vihsd/reference_test.csv `
  --output artifacts/runs/visobert_vihsd_seed42/cli_verify_test
```

### 3.6 Standalone Inference on New Splits (e.g., Robustness or Temporal Slices)

```bash
python -m vitoxic_robust.adapters.visobert predict \
  --checkpoint-dir artifacts/runs/visobert_vihsd_seed42/best_model \
  --input-csv data/vihsd/test.csv \
  --split test \
  --reference-csv data/vihsd/reference_test.csv \
  --output-dir artifacts/runs/visobert_vihsd_seed42/re_eval_test \
  --device cuda
```

---

## 4. Saved Run Artifacts

Each run directory under `artifacts/runs/<run_name>/` contains:

- `best_model/`: best dev-checkpoint weights, `config.json`, `sentencepiece.bpe.model`, `visobert_tokenizer_meta.json`
- `train.log` and `train_history.json`: step/epoch loss and dev metrics
- `predictions_{dev,test}.csv`: official ViToxic-Robust prediction CSVs
- `probabilities_{dev,test}.csv`: class softmax probabilities for error analysis
- `eval_{dev,test}/metrics.json`, `metrics.csv`, `metrics_extended.json`: strict evaluator outputs + Weighted F1
- `summary.json`: separated `[GROUP RESULT]` / `[SMOKE TEST]` vs `[LITERATURE]` comparison
- `run_manifest.json`: git commit SHA/dirty state, environment/CUDA versions, peak VRAM, dataset hashes, tokenizer metadata, config, and CLI command
