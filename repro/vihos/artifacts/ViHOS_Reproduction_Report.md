# NLP-34: Báo cáo Tái lập ViHOS (PhoBERT + XLM-RoBERTa + BiLSTM-CRF)

## 1. Tuân thủ Protocol thực nghiệm (NLP-00, ViHOS EACL 2023)
- **Bài toán & Nhãn:** Trích xuất vùng ngôn từ thù ghét/công kích tiếng Việt (`ViHOS` — Vietnamese Hate and Offensive Spans Detection) theo chuẩn gán nhãn tuần tự BIO (`O`, `B-T`, `I-T`).
- **Split & Data Hygiene:** Giữ nguyên split chính thức từ `phusroyal/ViHOS` (`8,844` train / `1,106` dev / `1,106` test). Đọc CSV với `keep_default_na=False` để bảo toàn token như `NA`, `nan`, `null`; không trộn với `ViHSD` hay `ViCTSD`.
- **Chọn Checkpoint & Đánh giá:** Chọn checkpoint tốt nhất hoàn toàn dựa trên `All-Spans Char F1` của tập `dev`. Tập `test` chỉ đánh giá 1 lần trên checkpoint tốt nhất.
- **Tách biệt Backbone & Mức token:** `PhoBERT` (`vinai/phobert-base-v2`) chạy ở mức **Word** (`*_BIO_Word.csv`), `XLM-RoBERTa` (`xlm-roberta-base`) chạy ở mức **Syllable** (`*_BIO_syllable.csv`), `BiLSTM-CRF + PhoW2V` chạy độc lập ở mức `syllable` hoặc `word` (mặc định `syllable`). Lưu ý `phobert-base-v2` khác bản `PhoBERT_Base` trong paper gốc EACL 2023.

## 2. Môi trường phần cứng & Kiểm toán dữ liệu ViHOS

- **Thiết bị / GPU:** `Tesla T4` (Total VRAM: `14912.69 MB`), CUDA `13.0`, `bf16_supported=True`
- **Phần mềm:** Python `3.13.18`, PyTorch `2.14.1+cu130`, Transformers `5.24.1`, pytorch-crf `0.7.2`

### 2.1. Thống kê phân bố Split, Span Buckets & Độ dài Token

| Split | Rows | Empty/Null | Intra-dups | Clean | Single | Multi | Word <=256 | Syl <=256 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 8844 | 0 | 12 | 4552 (51.47%) | 1970 (22.27%) | 2322 (26.26%) | 100.0% | 100.0% |
| dev | 1106 | 0 | 0 | 569 (51.45%) | 229 (20.71%) | 308 (27.85%) | 100.0% | 100.0% |
| test | 1106 | 0 | 1 | 575 (51.99%) | 235 (21.25%) | 296 (26.76%) | 100.0% | 100.0% |

### 2.2. Phân bố nhãn BIO (`O`, `B-T`, `I-T`) theo mức Syllable và Word

| Split | Level | Total Tokens | `O` | `B-T` | `I-T` | Max Len | p99 Len |
|---|---|---:|---:|---:|---:|---:|---:|
| train | Syllable | 112754 | 91598 (81.24%) | 10075 (8.94%) | 11081 (9.83%) | 162 | 67 |
| train | Word | 108432 | 89301 (82.36%) | 10077 (9.29%) | 9054 (8.35%) | 168 | 63 |
| dev | Syllable | 14476 | 11702 (80.84%) | 1329 (9.18%) | 1445 (9.98%) | 172 | 65 |
| dev | Word | 13948 | 11437 (82.00%) | 1328 (9.52%) | 1183 (8.48%) | 159 | 63 |
| test | Syllable | 13916 | 11379 (81.77%) | 1265 (9.09%) | 1272 (9.14%) | 85 | 59 |
| test | Word | 13424 | 11123 (82.86%) | 1264 (9.42%) | 1037 (7.72%) | 75 | 56 |

- **Cross-split normalized text overlap:** train∩dev=`0`, train∩test=`3`, dev∩test=`1`

### 2.3. Oracle Alignment Sanity Check (Token BIO -> Character Offsets)

| Level | Split | Oracle P | Oracle R | Oracle All F1 |
|---|---|---:|---:|---:|
| syllable | train | 0.9869 | 0.9991 | **0.9917** |
| syllable | dev | 0.9893 | 0.9983 | **0.9930** |
| syllable | test | 0.9866 | 0.9984 | **0.9913** |
| word | train | 0.9915 | 0.9999 | **0.9945** |
| word | dev | 0.9917 | 1.0000 | **0.9946** |
| word | test | 0.9909 | 0.9999 | **0.9942** |

## 3. Kết quả Huấn luyện & Đánh giá chi tiết từng Mô hình

### 3.1. PhoBERT (Word-level)

- **Model:** `vinai/phobert-base-v2` | **Level:** `word` | **Parameters:** `134,409,987`
- **Hyperparameters:** `seed=42` | `precision=fp16` | `lr=2e-05` | `effective_batch=16` (`16 × 1`) | `max_epochs=10` | `patience=3`
- **Max Sequence Length:** `256` | **Weight Decay:** `0.01`
- **Best Epoch (theo dev All-Spans Char F1):** `Epoch 5` (`dev All F1 = 0.8147`) | **Early stop tại Epoch 8** | **Tổng thời gian train+val:** `517.53s`

| Epoch | Train Loss | Dev Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Single F1 | Dev Multi F1 | Dev All F1 | Dev Token F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.4990 | 0.3373 | 59.89 | 5426.94 | 0.6124 | 0.6384 | 0.7847 | 0.5783 |
| 2 | 0.3025 | 0.3084 | 60.86 | 5426.94 | 0.6898 | 0.6968 | 0.8070 | 0.6105 |
| 3 | 0.2353 | 0.3183 | 60.59 | 5426.94 | 0.7216 | 0.7201 | 0.8056 | 0.6133 |
| 4 | 0.1823 | 0.3492 | 60.33 | 5426.94 | 0.7509 | 0.7167 | 0.8062 | 0.5848 |
| 5 | 0.1386 | 0.3726 | 60.51 | 5426.94 | 0.7477 | 0.7137 | 0.8147 | 0.5938 |
| 6 | 0.1092 | 0.4161 | 60.53 | 5425.44 | 0.7318 | 0.7072 | 0.8060 | 0.5758 |
| 7 | 0.0846 | 0.4311 | 60.07 | 5427.94 | 0.7328 | 0.7136 | 0.8025 | 0.5889 |
| 8 | 0.0696 | 0.4573 | 60.36 | 5428.44 | 0.7306 | 0.7112 | 0.8086 | 0.6136 |

#### vinai/phobert-base-v2 (Best Epoch 5) — dev (n=1106)
- **All-Spans Char F1 (metric chính):** `0.8147` (`P=0.8531`, `R=0.8222`)
- **Token F1 (seqeval):** `0.5938`
- **Peak VRAM (allocated / reserved):** `4407.7 MB` / `4652.0 MB`
- **Runtime:** `1.245s` (`888.35 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `69`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 569 | 0.8963 | 0.8963 | 0.8963 |
| Single-span | 229 | 0.7901 | 0.7827 | 0.7477 |
| Multi-span | 308 | 0.8201 | 0.7147 | 0.7137 |
| Span-only | 537 | 0.8073 | 0.7437 | 0.7282 |
| **All** | 1106 | 0.8531 | 0.8222 | 0.8147 |

Token-level BIO Metrics (Accuracy=`88.84%`, Macro-F1=`71.30%`, Total tokens=`13948`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 92.73% | 95.98% | 94.33% | 11437 |
| `B-T` | 73.50% | 69.95% | 71.68% | 1328 |
| `I-T` | 57.38% | 41.08% | 47.88% | 1183 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 10977 | 215 | 245 |
| **B-T** | 283 | 929 | 116 |
| **I-T** | 577 | 120 | 486 |

#### vinai/phobert-base-v2 (Best Epoch 5) — test (n=1106)
- **All-Spans Char F1 (metric chính):** `0.8282` (`P=0.8493`, `R=0.8483`)
- **Token F1 (seqeval):** `0.5850`
- **Peak VRAM (allocated / reserved):** `4374.79 MB` / `4582.0 MB`
- **Runtime:** `1.13s` (`978.76 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `73`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 575 | 0.9252 | 0.9252 | 0.9252 |
| Single-span | 235 | 0.7287 | 0.7621 | 0.7066 |
| Multi-span | 296 | 0.7975 | 0.7673 | 0.7362 |
| Span-only | 531 | 0.7671 | 0.7650 | 0.7231 |
| **All** | 1106 | 0.8493 | 0.8483 | 0.8282 |

Token-level BIO Metrics (Accuracy=`90.12%`, Macro-F1=`74.74%`, Total tokens=`13424`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 94.41% | 95.69% | 95.05% | 11123 |
| `B-T` | 72.89% | 69.78% | 71.30% | 1264 |
| `I-T` | 60.85% | 55.16% | 57.87% | 1037 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 10644 | 236 | 243 |
| **B-T** | 257 | 882 | 125 |
| **I-T** | 373 | 92 | 572 |

### 3.2. XLM-RoBERTa (Syllable-level)

- **Model:** `xlm-roberta-base` | **Level:** `syllable` | **Parameters:** `277,455,363`
- **Hyperparameters:** `seed=42` | `precision=fp16` | `lr=2e-05` | `effective_batch=8` (`8 × 1`) | `max_epochs=10` | `patience=3`
- **Max Sequence Length:** `256` | **Weight Decay:** `0.01`
- **Best Epoch (theo dev All-Spans Char F1):** `Epoch 10` (`dev All F1 = 0.8092`) | **Chạy đủ 10 epochs** | **Tổng thời gian train+val:** `2041.65s`

| Epoch | Train Loss | Dev Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Single F1 | Dev Multi F1 | Dev All F1 | Dev Token F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5091 | 0.3801 | 179.49 | 7395.3 | 0.5800 | 0.5991 | 0.7472 | 0.5081 |
| 2 | 0.3511 | 0.3646 | 180.1 | 7395.3 | 0.6990 | 0.6896 | 0.7518 | 0.5361 |
| 3 | 0.2821 | 0.3893 | 180.54 | 7394.8 | 0.6640 | 0.6731 | 0.7933 | 0.5829 |
| 4 | 0.2252 | 0.4404 | 180.4 | 7395.3 | 0.6756 | 0.6928 | 0.7975 | 0.5854 |
| 5 | 0.1716 | 0.4955 | 180.0 | 7395.3 | 0.6900 | 0.6809 | 0.8072 | 0.5845 |
| 6 | 0.1340 | 0.5203 | 181.24 | 7395.3 | 0.6981 | 0.6931 | 0.8005 | 0.5997 |
| 7 | 0.1067 | 0.5914 | 181.0 | 7395.3 | 0.7005 | 0.6999 | 0.8011 | 0.5904 |
| 8 | 0.0872 | 0.6610 | 180.88 | 7395.3 | 0.7026 | 0.6986 | 0.8084 | 0.5900 |
| 9 | 0.0679 | 0.6891 | 182.75 | 7395.3 | 0.7025 | 0.6997 | 0.8059 | 0.5968 |
| 10 | 0.0580 | 0.7336 | 181.14 | 7394.8 | 0.7062 | 0.7053 | 0.8092 | 0.6022 |

#### xlm-roberta-base (Best Epoch 10) — dev (n=1106)
- **All-Spans Char F1 (metric chính):** `0.8092` (`P=0.8421`, `R=0.8168`)
- **Token F1 (seqeval):** `0.6022`
- **Peak VRAM (allocated / reserved):** `6556.74 MB` / `6776.0 MB`
- **Runtime:** `2.095s` (`527.92 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `60`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 569 | 0.9069 | 0.9069 | 0.9069 |
| Single-span | 229 | 0.7440 | 0.7423 | 0.7062 |
| Multi-span | 308 | 0.7953 | 0.7058 | 0.7053 |
| Span-only | 537 | 0.7734 | 0.7214 | 0.7057 |
| **All** | 1106 | 0.8421 | 0.8168 | 0.8092 |

Token-level BIO Metrics (Accuracy=`87.90%`, Macro-F1=`71.84%`, Total tokens=`14476`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 91.80% | 95.40% | 93.57% | 11702 |
| `B-T` | 72.03% | 70.35% | 71.18% | 1329 |
| `I-T` | 61.46% | 43.25% | 50.77% | 1445 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 11164 | 246 | 292 |
| **B-T** | 294 | 935 | 100 |
| **I-T** | 703 | 117 | 625 |

#### xlm-roberta-base (Best Epoch 10) — test (n=1106)
- **All-Spans Char F1 (metric chính):** `0.8120` (`P=0.8331`, `R=0.8303`)
- **Token F1 (seqeval):** `0.5647`
- **Peak VRAM (allocated / reserved):** `6534.34 MB` / `6744.0 MB`
- **Runtime:** `2.098s` (`527.17 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `56`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 575 | 0.9078 | 0.9078 | 0.9078 |
| Single-span | 235 | 0.7282 | 0.7478 | 0.7003 |
| Multi-span | 296 | 0.7714 | 0.7452 | 0.7144 |
| Span-only | 531 | 0.7523 | 0.7463 | 0.7082 |
| **All** | 1106 | 0.8331 | 0.8303 | 0.8120 |

Token-level BIO Metrics (Accuracy=`88.57%`, Macro-F1=`73.15%`, Total tokens=`13916`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 93.38% | 94.76% | 94.06% | 11379 |
| `B-T` | 69.07% | 68.85% | 68.96% | 1265 |
| `I-T` | 60.61% | 52.75% | 56.41% | 1272 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 10783 | 275 | 321 |
| **B-T** | 279 | 871 | 115 |
| **I-T** | 486 | 115 | 671 |

### 3.3. BiLSTM-CRF + PhoW2V

- **Model:** `BiLSTM-CRF (syllable)` | **Level:** `syllable` | **Parameters:** `1,825,270`
- **Hyperparameters:** `seed=42` | `precision=fp32` | `lr=0.001` | `effective_batch=64` (`64 × 1`) | `max_epochs=30` | `patience=5`
- **Kiến trúc & Embedding:** `emb_dim=100`, `hidden_dim=256`, `layers=2`, `dropout=0.3` | **Vocab:** `11937` | **PhoW2V loaded:** `True` (hits: `6228/11937`, `52.17%`)
- **Best Epoch (theo dev All-Spans Char F1):** `Epoch 7` (`dev All F1 = 0.7753`) | **Early stop tại Epoch 12** | **Tổng thời gian train+val:** `194.72s`

| Epoch | Train Loss | Dev Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Single F1 | Dev Multi F1 | Dev All F1 | Dev Token F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5551 | 0.4193 | 16.78 | 100.22 | 0.4274 | 0.5188 | 0.7194 | 0.3844 |
| 2 | 0.3676 | 0.3697 | 14.42 | 100.2 | 0.5979 | 0.6035 | 0.7611 | 0.4624 |
| 3 | 0.3050 | 0.3503 | 14.75 | 100.28 | 0.6236 | 0.6166 | 0.7719 | 0.4628 |
| 4 | 0.2560 | 0.3474 | 14.93 | 99.03 | 0.6233 | 0.6129 | 0.7681 | 0.4977 |
| 5 | 0.2221 | 0.3569 | 14.13 | 100.84 | 0.6424 | 0.6219 | 0.7727 | 0.5043 |
| 6 | 0.1909 | 0.3736 | 15.02 | 99.53 | 0.6380 | 0.6322 | 0.7702 | 0.5143 |
| 7 | 0.1684 | 0.3702 | 14.5 | 102.61 | 0.6471 | 0.6339 | 0.7753 | 0.5069 |
| 8 | 0.1461 | 0.3837 | 14.5 | 100.11 | 0.6415 | 0.6293 | 0.7638 | 0.4835 |
| 9 | 0.1318 | 0.4011 | 14.49 | 99.07 | 0.6319 | 0.6274 | 0.7676 | 0.5134 |
| 10 | 0.1169 | 0.4296 | 14.7 | 102.84 | 0.6345 | 0.6171 | 0.7653 | 0.4873 |
| 11 | 0.1077 | 0.4454 | 14.69 | 100.34 | 0.6418 | 0.6281 | 0.7744 | 0.5089 |
| 12 | 0.0962 | 0.4648 | 14.26 | 99.47 | 0.6539 | 0.6295 | 0.7691 | 0.5234 |

#### BiLSTM-CRF (syllable) (Best Epoch 7) — dev (n=1106)
- **All-Spans Char F1 (metric chính):** `0.7753` (`P=0.8110`, `R=0.7876`)
- **Token F1 (seqeval):** `0.5069`
- **Peak VRAM (allocated / reserved):** `100.63 MB` / `134.0 MB`
- **Runtime:** `1.096s` (`1009.12 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `10`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 569 | 0.9033 | 0.9033 | 0.9033 |
| Single-span | 229 | 0.6770 | 0.6954 | 0.6471 |
| Multi-span | 308 | 0.7400 | 0.6425 | 0.6339 |
| Span-only | 537 | 0.7132 | 0.6650 | 0.6395 |
| **All** | 1106 | 0.8110 | 0.7876 | 0.7753 |

Token-level BIO Metrics (Accuracy=`85.60%`, Macro-F1=`66.87%`, Total tokens=`14476`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 90.54% | 94.23% | 92.35% | 11702 |
| `B-T` | 70.26% | 59.37% | 64.36% | 1329 |
| `I-T` | 48.98% | 39.79% | 43.91% | 1445 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 11027 | 233 | 442 |
| **B-T** | 383 | 789 | 157 |
| **I-T** | 769 | 101 | 575 |

#### BiLSTM-CRF (syllable) (Best Epoch 7) — test (n=1106)
- **All-Spans Char F1 (metric chính):** `0.7761` (`P=0.8051`, `R=0.7944`)
- **Token F1 (seqeval):** `0.4647`
- **Peak VRAM (allocated / reserved):** `98.15 MB` / `134.0 MB`
- **Runtime:** `0.902s` (`1226.16 samples/s`)
- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `5`

| Bucket | Count | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Clean | 575 | 0.8800 | 0.8800 | 0.8800 |
| Single-span | 235 | 0.6798 | 0.7120 | 0.6537 |
| Multi-span | 296 | 0.7590 | 0.6935 | 0.6714 |
| Span-only | 531 | 0.7239 | 0.7017 | 0.6635 |
| **All** | 1106 | 0.8051 | 0.7944 | 0.7761 |

Token-level BIO Metrics (Accuracy=`86.27%`, Macro-F1=`67.87%`, Total tokens=`13916`):

| Tag | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `O` | 92.17% | 93.68% | 92.92% | 11379 |
| `B-T` | 67.22% | 57.39% | 61.92% | 1265 |
| `I-T` | 48.82% | 48.74% | 48.78% | 1272 |

BIO Confusion Matrix (rows = true, cols = pred):

| True \ Pred | O | B-T | I-T |
|---|---:|---:|---:|
| **O** | 10660 | 254 | 465 |
| **B-T** | 354 | 726 | 185 |
| **I-T** | 552 | 100 | 620 |

## 4. So sánh tổng hợp 3 mô hình & Đối chiếu Paper (EACL 2023 — Table 3 Full Data)

### 4.1. So sánh trên tập `test.csv` chuẩn (n=1,106) với Paper EACL 2023

| Mô hình / Nguồn | Level | Single F1 | Multi F1 | Span-only F1 | Clean F1 | All P | All R | All F1 | Token F1 | Train Peak VRAM / Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BiLSTM-CRF + Pho2W_syllable (Paper EACL 2023) | Syllable | 0.4329 | 0.5068 | N/A | N/A | 0.7452 | 0.7769 | **0.7453** | N/A | Số liệu gốc Paper |
| XLM-R_Base (Paper EACL 2023) | Syllable | 0.7203 | 0.7327 | N/A | N/A | 0.7766 | 0.7574 | **0.7467** | N/A | Số liệu gốc Paper |
| XLM-R_Large (Paper EACL 2023) | Syllable | 0.7214 | 0.7357 | N/A | N/A | 0.8071 | 0.7887 | **0.7770** | N/A | Số liệu gốc Paper |
| BiLSTM-CRF + Pho2W_word (Paper EACL 2023) | Word | 0.3594 | 0.4013 | N/A | N/A | 0.6823 | 0.7489 | **0.7036** | N/A | Số liệu gốc Paper |
| PhoBERT_Base (Paper EACL 2023) | Word | 0.7016 | 0.7092 | N/A | N/A | 0.7870 | 0.7680 | **0.7569** | N/A | Số liệu gốc Paper |
| PhoBERT_Large (Paper EACL 2023) | Word | 0.7067 | 0.7321 | N/A | N/A | 0.8028 | 0.7835 | **0.7716** | N/A | Số liệu gốc Paper |
| `vinai/phobert-base-v2` (NLP-34 Colab) | word | 0.7066 | 0.7362 | 0.7231 | 0.9252 | 0.8493 | 0.8483 | **0.8282** | 0.5850 | Train `5428.44 MB`, Test `4374.79 MB`, Epoch 5 |
| `xlm-roberta-base` (NLP-34 Colab) | syllable | 0.7003 | 0.7144 | 0.7082 | 0.9078 | 0.8331 | 0.8303 | **0.8120** | 0.5647 | Train `7395.3 MB`, Test `6534.34 MB`, Epoch 10 |
| `BiLSTM-CRF (syllable)` (NLP-34 Colab) | syllable | 0.6537 | 0.6714 | 0.6635 | 0.8800 | 0.8051 | 0.7944 | **0.7761** | 0.4647 | Train `102.84 MB`, Test `98.15 MB`, Epoch 7 |

## 5. Đối chiếu dự đoán song song trên bình luận mẫu

> **Trạng thái:** Chưa có file `sample_comments_comparison.json`.

## 6. Ghi nhận kỹ thuật & Sai lệch so với kế hoạch / Paper

- **Backbone PhoBERT:** Notebook dùng `vinai/phobert-base-v2` (Word-level) thay cho `vinai/phobert-base` trong paper EACL 2023; cần ghi rõ khi đối chiếu với `PhoBERT_Base` (`0.7569`).
- **BiLSTM-CRF + PhoW2V:** Đã nạp PhoW2V tại `/content/word2vec_vi_syllables_100dims.txt` với tỷ lệ hit `6228/11937` (`52.17%`).
- **Giới hạn trần Oracle Alignment (`test.csv`):** Syllable đạt `0.9913`, Word đạt `0.9942` — phản ánh sai số nhỏ khi ánh xạ ngược chuỗi token BIO về character offsets trên text gốc.
- **Tóm tắt hiệu năng & VRAM các mô hình đã chạy:** `phobert` (Epoch 5/8, Test All F1=`0.8282`, Train Peak VRAM=`5428.44 MB`, Total=`517.53s`); `xlmr` (Epoch 10/10, Test All F1=`0.8120`, Train Peak VRAM=`7395.3 MB`, Total=`2041.65s`); `bilstm_crf` (Epoch 7/12, Test All F1=`0.7761`, Train Peak VRAM=`102.84 MB`, Total=`194.72s`).
- **Phân rã metric (`All F1` vs `Span-only F1` vs Paper Table 3):** Trên `test.csv`, có `575/1106` (`51.99%`) câu `Clean` (không có span độc hại, quy ước `char_prf1([], []) = 1.0`). Do đó `All F1` là trung bình gộp giữa `Clean F1` (`0.8800`–`0.9252`) và `Span-only F1` (`0.6635`–`0.7231`), giải thích vì sao `All F1` cao hơn bảng Paper ngay cả khi `Single F1` / `Multi F1` sát hoặc thấp hơn nhẹ.
- **Hội tụ & trần số Epoch:** `xlmr` (Best Epoch 10/10) chạy hết trần `EPOCHS` mà chưa kích hoạt early stopping (dù `dev_loss` tăng dần ở các epoch cuối); có thể cân nhắc tăng nhẹ `EPOCHS` hoặc tinh chỉnh regularization nếu cần.
- **Ràng buộc chuyển tiếp BIO (`O -> I-T`):** `pytorch-crf` học ma trận chuyển tiếp mềm chứ không hard-mask chuyển tiếp cấm, nên `BiLSTM-CRF` vẫn còn `5` lỗi `O -> I-T` trên `test.csv` (thấp hơn so với các mô hình Transformer giải mã độc lập từng token).
- **Kiểm toán 3 notebook gốc trong `codes/Models/` của tác giả:** Không thể chạy nguyên bản `PhoBERT_HOS.ipynb`, `XLMR_HOS.ipynb`, `BiLSTM-CRF _HOS_.ipynb` do phụ thuộc TF `1.15.0` / Keras `2.2.4`, sai kích thước linear cho `phobert-large` (`1024` vs `768`), đọc nhầm schema cột CSV (`text`/`spans` thay vì `Word`/`Tag`/`content`/`index_spans`), cắt `max_len=64`/`10` không align subword, và chấm `macro-F1` trên cả token padding; vì vậy toàn bộ thực nghiệm NLP-34 được chuẩn hóa sang pipeline PyTorch 2.x BIO sạch.
- **Phạm vi NLP-00:** ViHOS là tập Foundation benchmark cho bài toán trích xuất span ở mức BIO; không trộn trực tiếp nhãn/tập dữ liệu này vào DualSense Core, Robustness hoặc Temporal evaluation.
