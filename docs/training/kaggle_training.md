# GPU training: Kaggle and Colab

Trains DualSense-FS architecture B on the 10k silver+synthetic set ([dataset_10k.md](../data/dataset_10k.md)) on a Kaggle GPU (or Colab, see below). These are smoke runs: it checks that the pipeline trains end to end on GPU. Its scores are not benchmark, Core, robustness or temporal results.

## Pieces

- `src/vitoxic_robust/pipelines/train_dualsense.py`: trains a SentencePiece BPE tokenizer on train rows only, trains the model, selects the checkpoint on dev behavior macro-F1, then scores dev and test once. Metrics are reported per source (`REAL_VIHSD_VIHOS`, `SYNTHETIC_AI`): behavior macro-F1, per-class P/R/F1, confusion matrix, HATE precision/recall/F1 on rows with known HATE, and trigger token F1. `predictions.csv` keeps `example_id, gold_label, predicted_label, model_name, split, seed` plus source and HATE columns.
- `configs/dualsense_fs.yaml`, `configs/dualsense_pt_visobert.yaml`, `configs/dualsense_pt_visobert_l3.yaml`: architecture B with a from-scratch encoder, with a ViSoBERT encoder (last layer) and with a ViSoBERT encoder (layer -3). `kaggle_package.py --config` is repeatable and the kernel runs every packaged config in turn. The from-scratch config uses d_model 256, 4 layers, BPE 8k, 15 epochs, batch 64, AdamW 5e-4, weighted behavior CE.
- `scripts/kaggle_package.py`: builds `data/kaggle_build/dataset/` (data, config, code as `vitoxic_src.zip`, `build_info.json` with commit SHA, dirty files and SHA-256 of data and code) and `data/kaggle_build/kernel/` (private GPU script kernel). It uploads nothing.

Single-event supervision: each comment gets its comment-level behavior and the spans of its most severe event. NORMAL comments supervise behavior only. UNKNOWN target state, unknown basis and spans outside the token window are masked. HATE is derived at inference: ATTACK/HARM and IDENTITY_BASED probability > 0.5.

## Local checks done (2026-12-13, CPU)

- `python -m unittest discover -s tests`: 33 tests OK at the time of the first run (36 after the pretrained-encoder changes), including label construction (`tests/test_train_dualsense.py`).
- Tiny CPU run (`--limit 400`, small model, 2 epochs) and a run importing the code from the packaged zip (`--limit 200`, 1 epoch): both finished and wrote `best.pt`, `metrics.json`, `predictions.csv`, `run_meta.json`. These runs only check plumbing; their numbers mean nothing.
- `--require-gpu` exits with an error when CUDA is unavailable, so the Kaggle run cannot fall back to CPU silently.

## Commands

Commit the code first so `build_info.json` names a commit that contains it (the zip SHA-256 is recorded either way).

```
python scripts/kaggle_package.py --owner <kaggle-username>
python -m kaggle datasets create -p data/kaggle_build/dataset
python -m kaggle kernels push -p data/kaggle_build/kernel --accelerator NvidiaTeslaT4
python -m kaggle kernels status <kaggle-username>/vitoxic-dualsense-fs-smoke
python -m kaggle kernels output <kaggle-username>/vitoxic-dualsense-fs-smoke -p runs/kaggle_smoke
```

- `datasets create` makes a **private** dataset (no `--public`). For a later data or code change: `python -m kaggle datasets version -p data/kaggle_build/dataset -m "<message>"`, then push the kernel again.
- The kernel uses T4 (`--accelerator NvidiaTeslaT4`); recent PyTorch builds no longer support the P100 architecture. The accelerator name is passed to the Kaggle API as is; if Kaggle rejects it, push without `--accelerator` (the metadata has `enable_gpu: true`).
- Outputs land in `/kaggle/working/run` and are downloaded to `runs/` (ignored by git).
- The Kaggle CLI here is the Python package (`python -m kaggle`, version 2.2.4); no `kaggle` executable is on PATH.
- On Windows, CLI 2.2.4 fails with `-p data/kaggle_build/dataset` (it builds its upload-info file name from the path and only replaces `\\`). Run from inside the folder instead: `cd data/kaggle_build/dataset` then `python -m kaggle datasets create -p .` (same for the kernel folder).
- Kaggle extracts `vitoxic_src.zip` into a `vitoxic_src/` folder; the kernel imports from either form.

## Data handling

Uploading sends offensive real comments (ViHSD/ViHOS, MIT per cards; original platform rights unverified) and synthetic comments to Kaggle as a private dataset. Do not make it public or redistribute it.

## Colab alternative

When the Kaggle GPU queue is long, the same packaged bundle runs on a Colab GPU: zip the files of `data/kaggle_build/dataset/` (without `dataset-metadata.json`), upload the zip to `/content`, unzip, add `vitoxic_src.zip` to `sys.path` and call `train_dualsense.main()` once per YAML, as `train_kernel.py` does. Do not download the `best.pt` checkpoints (about 400 MB each for the ViSoBERT runs); zip `metrics.json`, `predictions.csv`, `run_meta.json` and the tokenizer only.

## Results

See [experiment_results.md](experiment_results.md).
