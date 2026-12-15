# NLP-15: Báo cáo Tái lập ViHateT5 trên ViHSD

## 1. Tuân thủ Protocol thực nghiệm (NLP-8, NLP-29, NLP-31)
- **Bài toán & Nhãn:** Phân loại 3 lớp trên `ViHSD` (`0 -> CLEAN`, `1 -> OFFENSIVE`, `2 -> HATE`).
- **Task Prefix:** `"hate-speech-detection: " + free_text`.
- **Split & Data Hygiene:** Giữ nguyên split gốc `sonlam1102/vihsd` (`24,048` train / `2,672` validation / `6,680` test). Không dùng nhãn AI của VOZ-HSD để fine-tune downstream; không trộn ViCTSD hoặc ViHOS.
- **Chọn Checkpoint:** Chọn checkpoint tốt nhất hoàn toàn dựa trên `Macro-F1` của tập `validation` (dev). Tập `test` chỉ đánh giá 1 lần sau khi chốt mô hình.
- **Tách biệt Multi-task vs Single-task (NLP-29):** Đánh giá riêng checkpoint đa nhiệm công bố sẵn (`tarudesu/ViHateT5-base-HSD`, đã học cả ViHSD + ViCTSD + ViHOS) và kết quả fine-tune đơn nhiệm từ `tarudesu/ViHateT5-base` trên riêng ViHSD để đối chứng công bằng với PhoBERT / ViSoBERT.

## 2. Môi trường phần cứng cục bộ & Kiểm toán dữ liệu ViHSD
- **GPU cục bộ:** `NVIDIA GeForce RTX 3050 6GB Laptop GPU` (Total VRAM: `6143.5 MB`), CUDA `12.4`, `bf16_supported=True`
- **Phần mềm:** Python `3.12.10`, PyTorch `2.6.0+cu124`, Transformers `4.57.6`, Datasets `3.6.0`

| Split | Rows | Empty/Null | Intra-dups | CLEAN | OFFENSIVE | HATE | Token <=256 |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 24048 | 2 | 1518 | 19886 (82.69%) | 1606 (6.68%) | 2556 (10.63%) | 99.96% |
| validation | 2672 | 0 | 22 | 2190 (81.96%) | 212 (7.93%) | 270 (10.10%) | 100.0% |
| test | 6680 | 0 | 105 | 5548 (83.05%) | 444 (6.65%) | 688 (10.30%) | 99.97% |

- **Cross-split normalized text overlap:** train∩val=`319`, train∩test=`787`, val∩test=`92`

## 3. Đánh giá đối chứng Checkpoint Đa nhiệm Công bố (`tarudesu/ViHateT5-base-HSD`)
> **Lưu ý (NLP-29):** Checkpoint này được tác giả fine-tune đa nhiệm (ViHSD + ViCTSD + ViHOS), không tương đương trực tiếp với fine-tune đơn nhiệm.

### 3.1. Chạy cục bộ trên RTX 3050 (`fp32`, `batch_size=32`)
#### ViHateT5-base-HSD (Local RTX 3050, FP32) — validation (n=2672)
- **Macro-F1 (metric chính):** `71.16%`
- **Weighted-F1:** `88.38%` | **Accuracy:** `88.66%`
- **Peak VRAM (allocated / reserved):** `1184.26 MB` / `1660.0 MB`
- **Runtime:** `23.083s` (`115.76 samples/s`)
- **Invalid / non-standard generations:** `0` (exact match: `2672/2672`)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 93.89% | 95.43% | 94.66% | 2190 |
| OFFENSIVE | 63.25% | 49.53% | 55.56% | 212 |
| HATE | 62.14% | 64.44% | 63.27% | 270 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 2090 | 34 | 66 |
| **OFFENSIVE** | 67 | 105 | 40 |
| **HATE** | 69 | 27 | 174 |

#### ViHateT5-base-HSD (Local RTX 3050, FP32) — test (n=6680)
- **Macro-F1 (metric chính):** `68.67%`
- **Weighted-F1:** `88.38%` | **Accuracy:** `88.76%`
- **Peak VRAM (allocated / reserved):** `1338.51 MB` / `1598.0 MB`
- **Runtime:** `55.51s` (`120.34 samples/s`)
- **Invalid / non-standard generations:** `0` (exact match: `6680/6680`)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 93.71% | 95.80% | 94.74% | 5548 |
| OFFENSIVE | 53.70% | 44.14% | 48.45% | 444 |
| HATE | 65.01% | 60.76% | 62.81% | 688 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 5315 | 95 | 138 |
| **OFFENSIVE** | 161 | 196 | 87 |
| **HATE** | 196 | 74 | 418 |

### 3.2. Chạy trên Google Colab (`bf16`, `batch_size=64`)
#### ViHateT5-base-HSD (Colab, bf16) — validation (n=2672)
- **Macro-F1 (metric chính):** `70.93%`
- **Weighted-F1:** `88.30%` | **Accuracy:** `88.59%`
- **Peak VRAM (allocated / reserved):** `916.76 MB` / `1174.0 MB`
- **Runtime:** `10.1s`
- **Invalid / non-standard generations:** `0`

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 93.85% | 95.43% | 94.63% | 2190 |
| OFFENSIVE | 62.50% | 49.53% | 55.26% | 212 |
| HATE | 62.09% | 63.70% | 62.89% | 270 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 2090 | 35 | 65 |
| **OFFENSIVE** | 67 | 105 | 40 |
| **HATE** | 70 | 28 | 172 |

#### ViHateT5-base-HSD (Colab, bf16) — test (n=6680)
- **Macro-F1 (metric chính):** `68.84%`
- **Weighted-F1:** `88.42%` | **Accuracy:** `88.80%`
- **Peak VRAM (allocated / reserved):** `1171.13 MB` / `1450.0 MB`
- **Runtime:** `11.876s`
- **Invalid / non-standard generations:** `0`

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 93.69% | 95.82% | 94.74% | 5548 |
| OFFENSIVE | 53.51% | 44.59% | 48.65% | 444 |
| HATE | 65.72% | 60.76% | 63.14% | 688 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 5316 | 97 | 135 |
| **OFFENSIVE** | 163 | 198 | 83 |
| **HATE** | 195 | 75 | 418 |

## 4. Tái lập Fine-tuning Đơn nhiệm (`tarudesu/ViHateT5-base` trên ViHSD — Google Colab)
- **Seed:** `42` | **LR:** `0.0003` | **Epochs:** `4` | **Effective Batch Size:** `32` (`16 × 2`)
- **Precision:** `bf16` | **Max source len:** `256`
- **Best Epoch (theo dev Macro-F1):** `Epoch 2` (`dev Macro-F1 = 70.70%`) | **Tổng thời gian train+val:** `1015.27s`

| Epoch | Train Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Macro-F1 | Dev Acc |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.0312 | 242.8 | 4982.35 | 66.03% | 87.09% |
| 2 | 0.1414 | 244.66 | 4984.87 | 70.70% | 88.40% |
| 3 | 0.0820 | 242.49 | 4966.43 | 69.62% | 88.29% |
| 4 | 0.0430 | 244.2 | 4957.09 | 69.27% | 87.87% |

#### Single-task ViHateT5-base (Best Epoch 2, Colab bf16) — validation (n=2672)
- **Macro-F1 (metric chính):** `70.70%`
- **Weighted-F1:** `87.95%` | **Accuracy:** `88.40%`
- **Peak VRAM (allocated / reserved):** `1412.82 MB` / `1704.0 MB`
- **Runtime:** `5.157s`
- **Invalid / non-standard generations:** `0`

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 92.87% | 95.75% | 94.29% | 2190 |
| OFFENSIVE | 62.71% | 52.36% | 57.07% | 212 |
| HATE | 64.98% | 57.04% | 60.75% | 270 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 2097 | 44 | 49 |
| **OFFENSIVE** | 67 | 111 | 34 |
| **HATE** | 94 | 22 | 154 |

#### Single-task ViHateT5-base (Best Epoch 2, Colab bf16) — test (n=6680)
- **Macro-F1 (metric chính):** `67.98%`
- **Weighted-F1:** `87.70%` | **Accuracy:** `88.22%`
- **Peak VRAM (allocated / reserved):** `1622.61 MB` / `1980.0 MB`
- **Runtime:** `12.962s`
- **Invalid / non-standard generations:** `0`

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 92.66% | 95.73% | 94.17% | 5548 |
| OFFENSIVE | 54.40% | 45.95% | 49.82% | 444 |
| HATE | 65.97% | 54.94% | 59.95% | 688 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 5311 | 111 | 126 |
| **OFFENSIVE** | 171 | 204 | 69 |
| **HATE** | 250 | 60 | 378 |

### 4.1. Kiểm chứng lại checkpoint `best_model_st` trên GPU cục bộ RTX 3050
#### Single-task ViHateT5-base (Local RTX 3050 verify, bf16) — validation (n=2672)
- **Macro-F1 (metric chính):** `70.74%`
- **Weighted-F1:** `87.94%` | **Accuracy:** `88.40%`
- **Peak VRAM (allocated / reserved):** `705.59 MB` / `838.0 MB`
- **Runtime:** `15.14s` (`176.48 samples/s`)
- **Invalid / non-standard generations:** `0` (exact match: `2672/2672`)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 92.83% | 95.75% | 94.27% | 2190 |
| OFFENSIVE | 62.71% | 52.36% | 57.07% | 212 |
| HATE | 65.25% | 57.04% | 60.87% | 270 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 2097 | 44 | 49 |
| **OFFENSIVE** | 68 | 111 | 33 |
| **HATE** | 94 | 22 | 154 |

#### Single-task ViHateT5-base (Local RTX 3050 verify, bf16) — test (n=6680)
- **Macro-F1 (metric chính):** `67.93%`
- **Weighted-F1:** `87.69%` | **Accuracy:** `88.22%`
- **Peak VRAM (allocated / reserved):** `810.99 MB` / `944.0 MB`
- **Runtime:** `34.024s` (`196.33 samples/s`)
- **Invalid / non-standard generations:** `0` (exact match: `6680/6680`)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| CLEAN | 92.64% | 95.75% | 94.17% | 5548 |
| OFFENSIVE | 54.13% | 45.72% | 49.57% | 444 |
| HATE | 66.20% | 54.94% | 60.05% | 688 |

Confusion Matrix (rows = true, cols = pred):

| True \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| **CLEAN** | 5312 | 112 | 124 |
| **OFFENSIVE** | 172 | 203 | 69 |
| **HATE** | 250 | 60 | 378 |

## 5. So sánh tổng hợp với số liệu Paper (ACL 2024)
| Mô hình / Thiết lập | Bản chất | ViHSD Test Macro-F1 | Peak VRAM / Ghi chú |
|---|---|---:|---|
| ViHateT5-base-HSD (Paper ACL 2024) | Đa nhiệm (công bố bởi tác giả) | 68.67% | NVIDIA A6000, batch=32, max_len=256 |
| `tarudesu/ViHateT5-base-HSD` (Local RTX 3050) | Đa nhiệm (inference FP32) | 68.67% | Peak VRAM `1338.51 MB`, `55.51s` |
| `tarudesu/ViHateT5-base-HSD` (Colab) | Đa nhiệm (inference bf16) | 68.84% | Peak VRAM `1171.13 MB`, `11.876s` |
| `tarudesu/ViHateT5-base` → ViHSD (Colab FT) | Đơn nhiệm trên ViHSD (Best Epoch 2) | 67.98% | Train peak `4984.87 MB`, Test eval `1622.61 MB` |
| ViSoBERT (Paper ACL 2024) | Đơn nhiệm (đối chứng trong paper) | 67.71% | Chưa chạy tái lập cục bộ (NLP-14) |
| PhoBERT_v2 (Paper ACL 2024) | Đơn nhiệm (đối chứng trong paper) | 66.60% | Chưa chạy tái lập cục bộ (NLP-13) |

## 6. Ghi nhận kỹ thuật & Sai lệch so với kế hoạch ban đầu (NLP-31)
- **Thử nghiệm fine-tune cục bộ trên RTX 3050 6 GB (`bf16`):** Với `batch_size=4 × grad_accum=8`, Epoch 1 đạt `dev Macro-F1 = 66.38%`, `peak_VRAM = 2,705.61 MB`, thời gian `1,550.3s` (~25.8 phút/epoch). Với `batch_size=8 × 4` bị chạm ngưỡng VRAM khả dụng do Windows/trình duyệt chiếm ~1.7 GB gây WDDM paging chậm.
- **Chạy đủ 4 epochs trên Google Colab (`bf16`, `16 × 2 = 32`):** Hoàn tất 4 epochs trong `1,015.27s` (~16.9 phút), peak VRAM train `4,984.87 MB`, đạt đỉnh ở Epoch 2 (`dev Macro-F1 = 70.70%`, `test Macro-F1 = 67.98%`).
- **Đo độ bền & tập temporal (NLP-16, NLP-19):** Báo cáo này mới đo trên split gốc ViHSD; bước temporal test và robustness slices sẽ thực hiện riêng ở NLP-16/NLP-19 theo đúng protocol NLP-8.
