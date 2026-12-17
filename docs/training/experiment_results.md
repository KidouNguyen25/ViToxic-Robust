# DualSense training results (smoke runs)

Run logs for the 10k silver and synthetic set. These are pipeline smoke checks on silver rule labels and unreviewed synthetic labels, not benchmark, Core, robustness or temporal results. Real and synthetic scores are always reported separately. Setup and commands: [kaggle_training.md](kaggle_training.md). Data: [../data/dataset_10k.md](../data/dataset_10k.md).

### 2026-12-13, kernel version 1 (smoke)

- Kaggle Tesla T4, torch 2.11.0+cu130, 6.16M parameters, 105 s of training for 15 epochs; selected epoch 13 by dev behavior macro-F1.
- Dataset SHA-256 `897a9e70…0ba4`; code zip SHA-256 `2db285cc2488…` (`build_info.json`); repository commit `83c211f` does **not** contain this code yet (uncommitted).
- Outputs: `runs/kaggle_smoke/run/` (ignored by git): `metrics.json`, `predictions.csv`, `run_meta.json`, `best.pt`, tokenizer, kernel log.

| Split / source | n | Behavior macro-F1 | Accuracy | Trigger token F1 | HATE P / R / F1 (support) |
|---|---|---|---|---|---|
| dev, real | 419 | 0.633 (3 classes) | 0.692 | 0.576 | 0.60 / 0.25 / 0.35 (12) |
| dev, synthetic | 250 | 0.811 | 0.828 | 0.579 | 0.75 / 0.75 / 0.75 (24) |
| test, real | 964 | 0.515 (3 classes) | 0.689 | 0.550 | 0.65 / 0.28 / 0.39 (40) |
| test, synthetic | 249 | 0.771 | 0.791 | 0.693 | 1.00 / 0.72 / 0.84 (25) |

Findings:

- **Evaluation flaw in the 10k set:** every real NORMAL comment is in train. ViHSD CLEAN comments that appear in ViHOS all belong to the ViHSD train split, so real dev and test contain only toxic comments. Real macro-F1 therefore averages PROFANITY, ATTACK and HARM only, and false positives on clean real text are not measured. 22% of real test comments (213/964) were predicted NORMAL, all of them misses. Fixed in the next run (kernel version 2) by adding ViHSD dev/test CLEAN comments as NORMAL rows.
- Train loss falls to 0.04 while dev macro-F1 plateaus after epoch 6: the from-scratch model overfits 8k rows.
- Synthetic scores are much higher than real scores, as expected for prototypical generated text; do not pool them.
- Real HATE recall is low (0.25–0.28) on small supports.
- The log warns that `lr_scheduler.step()` ran before `optimizer.step()`: with fp16, GradScaler skipped the first optimizer step after an overflow. It shifts the schedule by one step and is harmless here.

### 2026-12-13, kernel version 2 (smoke, real dev/test now include NORMAL)

- Same code zip (SHA-256 `2db285cc2488…`) and config. New dataset SHA-256 `001ddb85…86bb8`: real dev/test gain 400/900 ViHSD CLEAN rows (`docs/dataset_10k.md`); real train is 5,318 rows. Rows: train 6,818, dev 1,069, test 2,113.
- Kaggle Tesla T4, 6.16M parameters, 89.5 s of training for 15 epochs; selected epoch 6 by dev behavior macro-F1 (all sources). Repository commit `83c211f` still does not contain this code (uncommitted).
- The kernel waited about one hour in the GPU queue (QUEUED) before it ran.
- Outputs: `runs/kaggle_smoke_v2/run/` (ignored by git).

| Split / source | n | Behavior macro-F1 (4 classes) | Accuracy | Trigger token F1 | HATE P / R / F1 (support) |
|---|---|---|---|---|---|
| dev, real | 819 | 0.553 | 0.695 | 0.554 | 0.24 / 1.00 / 0.38 (12) |
| dev, synthetic | 250 | 0.876 | 0.860 | 0.501 | 0.40 / 1.00 / 0.57 (24) |
| test, real | 1,864 | 0.508 | 0.692 | 0.546 | 0.23 / 0.68 / 0.34 (40) |
| test, synthetic | 249 | 0.714 | 0.731 | 0.632 | 0.60 / 0.84 / 0.70 (25) |

Real test per class (P / R / F1, support): NORMAL 0.74 / 0.73 / 0.74 (900), PROFANITY 0.40 / 0.41 / 0.41 (93), ATTACK 0.70 / 0.70 / 0.70 (841), HARM 0.16 / 0.23 / 0.19 (30).

Findings:

- False positives are now measured: 209 of 900 real test NORMAL comments (23%) were predicted ATTACK and 17 HARM; 198 of 841 real ATTACK comments were predicted NORMAL. Version 1 could not show this.
- The real scores are not comparable with version 1: the evaluation set changed (4 classes with a large NORMAL class, about 48% CLEAN) and train lost 1,300 real rows.
- HATE precision dropped to 0.23–0.24 with recall 0.68–1.0: the model over-predicts HATE on 12 and 40 real positives. Supports are small.
- Dev macro-F1 peaks at epoch 6 and stays flat while train loss falls to 0.03: the from-scratch model overfits. A pretrained encoder (the PhoBERT or ViSoBERT path) is the obvious next experiment.
- Results come from silver rule labels and unreviewed synthetic labels; they are a pipeline smoke check, not benchmark numbers.

### 2026-12-13, pretrained-encoder ablation (run on Colab T4, not Kaggle)

The Kaggle kernel `vitoxic-dualsense-pt-ablation` stayed in the queue for more than four hours, so the same bundle (same code zip, data and three configs, built from the same files) was run in a Colab notebook on a Tesla T4. Results are in `runs/colab_pt_ablation/` (ignored by Git; checkpoints were not downloaded because each `best.pt` is about 400 MB).

Provenance: dataset SHA-256 `001ddb85d8c2…` (v2 data, rows train 6,818 / dev 1,069 / test 2,113), git commit `83c211f` with uncommitted changes (the code zip SHA-256 starts with `10cd6d98a9e2`), seed 42, torch 2.14.1+cu130. All three runs share data, split and seed.

Configurations:

- `dualsense_fs`: architecture B with a from-scratch Transformer subword encoder, 6.16M parameters, 15 epochs, batch 64.
- `dualsense_pt_visobert`: ViSoBERT (`uitnlp/visobert`, revision `80164d17…`) as the subword encoder, last layer, 98.1M parameters, 8 epochs, batch 32, encoder lr 3e-5, other lr 5e-4.
- `dualsense_pt_visobert_l3`: same, but features from the third-from-last layer (`encoder_layer: -3`), following the layer choice reported in the OneIE paper.

Behavior macro-F1 (selected epoch by real+synthetic dev macro-F1; test was not used for selection):

| Run | Selected epoch | Train time | Dev real | Dev synthetic | Test real | Test synthetic |
|---|---|---|---|---|---|---|
| from-scratch | 6 | 91 s | 0.553 | 0.876 | 0.508 | 0.714 |
| ViSoBERT, last layer | 8 | 324 s | 0.715 | 0.978 | 0.663 | 0.939 |
| ViSoBERT, layer -3 | 7 | 298 s | 0.702 | 0.957 | 0.684 | 0.930 |

Real test, per-class F1 and HATE (P / R, support 40):

| Run | NORMAL | PROFANITY | ATTACK | HARM | HATE P / R | Trigger token F1 |
|---|---|---|---|---|---|---|
| from-scratch | 0.74 | 0.41 | 0.70 | 0.19 | 0.23 / 0.68 | 0.546 |
| ViSoBERT, last layer | 0.86 | 0.57 | 0.84 | 0.38 | 0.59 / 0.68 | 0.685 |
| ViSoBERT, layer -3 | 0.87 | 0.62 | 0.84 | 0.41 | 0.66 / 0.72 | 0.678 |

Findings:

- The pretrained encoder improves real test macro-F1 by about 0.15 to 0.18 and accuracy from 0.69 to 0.83. Gains appear in every class. HATE precision rises from 0.23 to 0.59 to 0.66 at similar or better recall.
- The from-scratch run reproduces the Kaggle version 2 numbers exactly (dev 0.553, test 0.508), so the Colab run matches the earlier Kaggle environment.
- Layer -1 versus layer -3 is not separated by this data. Layer -3 is lower on dev (0.702 vs 0.715) and higher on test (0.684 vs 0.663); both gaps are within what the small HARM and HATE supports (30 and 40 real test rows) and a single seed can produce. No conclusion about the layer choice should be drawn without more seeds.
- Both pretrained runs selected one of the last epochs (8 and 7 of 8), so training may not have converged; a longer schedule was not tried.
- The tokenizer finding that made this possible: loading ViSoBERT through `AutoTokenizer` (transformers 5.27) produced different pieces from the original SentencePiece BPE model on 587 of 600 sample rows. The pipeline therefore uses `sentencepiece` directly with the fairseq-style id mapping (`<s>`=0, `<pad>`=1, `</s>`=2, `<unk>`=3, other pieces = spm id + 1).
- Caveats: one seed per configuration; labels are rule-derived silver labels and unreviewed synthetic labels; the ViSoBERT license is not stated on its model card and must be confirmed with its owner before any redistribution of weights or derived checkpoints; ViSoBERT was evaluated on ViHSD by its authors, so indirect exposure to the ViHSD test text through pretraining cannot be excluded. These are pipeline results, not benchmark numbers.

Note: these runs used the first version of the 10k set. The set was rebuilt afterwards with accent-stripped keyword matching for comments without diacritics (labeler `silver-rules-0.3`, dataset SHA-256 `23d8afaa…5895c`). New runs are not comparable with the numbers above until the baselines are rerun on the rebuilt data.

### 2026-12-14, rebuilt data: global scoring and accent-stripping slice (Colab T4)

Data: the rebuilt 10k set (labeler `silver-rules-0.3`, SHA-256 `23d8afaa…5895c`; train 6,818 / dev 1,069 / test 2,113), so these runs are not comparable with the earlier tables. Code: global scorer and diacritics slice added to `train_dualsense.py` (commit not yet made). Seed 42, one run per configuration, outputs in `runs/colab_v3/` (ignored by Git).

Global scoring (`*_global`) scores the 16 valid (behavior, target state, basis) structures as local log-probabilities plus a learned weight vector over structure features, and trains with the OneIE-style loss `L_local + s(best structure) - s(gold structure)`. "Local" is the independent argmax of the same model.

Behavior macro-F1, real / synthetic:

| Run | Epoch | Dev real | Test real | Dev synthetic | Test synthetic | Test real, local decode |
|---|---|---|---|---|---|---|
| from-scratch | 8 | 0.565 | 0.536 | 0.842 | 0.673 | 0.536 |
| from-scratch + global | 14 | 0.547 | 0.544 | 0.845 | 0.738 | 0.543 |
| ViSoBERT | 7 | 0.672 | 0.699 | 0.974 | 0.942 | 0.699 |
| ViSoBERT + global | 3 | 0.669 | 0.644 | 0.967 | 0.942 | 0.647 |

Accent-stripping slice: macro-F1 on the dev or test comments that contain at least one Vietnamese diacritic (dev 1,008 / test 1,965 rows, real and synthetic scored separately), once as written and once with all diacritics removed. The slice is for measurement only and was not used for selection.

| Run | Test real, original | Test real, stripped | Test synthetic, original | Test synthetic, stripped |
|---|---|---|---|---|
| from-scratch | 0.533 | 0.359 | 0.674 | 0.435 |
| from-scratch + global | 0.542 | 0.376 | 0.733 | 0.452 |
| ViSoBERT | 0.694 | 0.541 | 0.946 | 0.764 |
| ViSoBERT + global | 0.639 | 0.534 | 0.945 | 0.673 |

Findings:

- Global scoring did not help in this setup. Real test macro-F1 moved by +0.008 (from-scratch) and -0.055 (ViSoBERT). The global and local decodes of the same model differ by at most 0.003 on real data, so the structure weights barely change predictions. The ViSoBERT run with global scoring peaked at epoch 3. With one seed per run, none of these gaps can be separated from noise, but there is no sign of a gain.
- Removing diacritics costs 0.15 to 0.17 macro-F1 on real test comments for every model, and 0.18 to 0.27 on synthetic ones. The pretrained encoder lifts both versions but loses about as much when the accents go: ViSoBERT on stripped text (0.541) is close to the from-scratch model on accented text (0.533).
- HATE supports are 13 (dev) and 42 (test) real rows, so HATE precision and recall are too noisy to compare.
- These are smoke results on silver and synthetic labels, not benchmark numbers.
