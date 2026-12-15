# ViSoBERT Reproduction on UIT-ViHSD (Nguyen Xuan Tung)

Reproducible fine-tuning and evaluation of **ViSoBERT** (`uitnlp/visobert`, Nguyen et al., EMNLP 2023) on the official three-class **UIT-ViHSD** benchmark (`CLEAN`, `OFFENSIVE`, `HATE`), aligned with the **ViToxic-Robust** evaluation contract (`vitoxic_robust.cli evaluate`).

## Directory Structure

- `configs/visobert.yaml` — Reproduction configuration matching Nguyen et al. (EMNLP 2023, Sec. 4.1) and `simpletransformers==0.63.11` defaults (`max_length=128`, `batch_size=40`, `lr=2e-5`, `10` epochs, `raw text` with no word segmentation).
- `src/visobert/` — Modular ViSoBERT reproduction package:
  - `tokenizer.py` — `NativeViSoBERTTokenizer` using `sentencepiece.SentencePieceProcessor` directly (guards against `transformers>=5` silently converting SentencePiece BPE `model_type=2` into `Unigram`).
  - `vihsd_data.py` — Official UIT-ViHSD ingestion, audit, manifest generation, leakage checks, and frozen reference CSV writer.
  - `train.py` — Full PyTorch fine-tuning, dev Macro-F1 checkpoint selection, best-checkpoint reload, and standalone prediction.
  - `metrics_ext.py` — Bridge to `vitoxic_robust.evaluation.metrics.evaluate` + Weighted F1 and separated `[GROUP RESULT]` vs `[LITERATURE]` comparison.
  - `cli.py` / `__main__.py` — CLI entrypoints (`audit-vihsd`, `train`, `predict`).
- `notebooks/visobert_vihsd_gpu_reproduction.ipynb` — End-to-end Google Colab / Kaggle GPU reproduction notebook.
- `tests/test_visobert_adapter.py` — Offline synthetic unit & integration tests.
- `docs/visobert_reproduction.md` — Detailed step-by-step reproduction guide.
- `artifacts/` — Technical analysis reports and UIT-ViHSD audit/manifest JSONs:
  - `ViSoBERT_ViHSD_Reproduction_Report.md`
  - `ViSoBERT_Architecture_Tokenizer_Analysis.md`
  - `ViSoBERT_Checkpoint_Smoke_Test_Report.md`
  - `vihsd_data_manifest.json`, `vihsd_audit_report.json`
- `outputs/visobert_vihsd_gpu_repro/` — Saved Colab Tesla T4 GPU reproduction metrics, logs, `run_manifest.json`, `summary.json`, `train_history.json`, and `predictions_{dev,test}.csv` (raw comments and model weights excluded).
- `outputs/smoke_test/` — Inference-only checkpoint smoke test script, JSON results, and execution log.

## Summary of GPU Reproduction Results (`seed=42`, Tesla T4)

| Split | n | Accuracy (%) | Weighted F1 (%) | Macro-F1 (%) | HATE Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dev (best — Epoch 4)** | 2,672 | 88.81 | 88.38 | **71.49** | 62.59 |
| **Test (`[GROUP RESULT]`)** | 6,680 | **88.52** | **88.01** | **67.66** | **61.19** |
| **Paper (`[LITERATURE]`, EMNLP 2023 Tab. 4)** | 6,680 | 88.51 | 88.31 | 68.77 | — |

## Quick Commands

Run from `Nguyen Xuan Tung/` (with repository root `../src` on `PYTHONPATH` or `vitoxic-robust` installed via `pip install -e ..`):

```powershell
python -m unittest discover -s tests -v
python -m src.visobert audit-vihsd --from-zip path\to\vihsd-main.zip --data-dir ..\data\vihsd --manifest-output ..\data\data_manifest.json --audit-output ..\data\vihsd\audit_report.json
python -m src.visobert train --config configs/visobert.yaml --data-dir ..\data\vihsd --output-dir ..\artifacts\runs\visobert_vihsd_seed42 --device cuda --precision fp16
```
