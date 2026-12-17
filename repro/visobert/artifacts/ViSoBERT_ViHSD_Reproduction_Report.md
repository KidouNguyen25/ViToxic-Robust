# Báo Cáo Tái Lập Mô Hình ViSoBERT Trên Tập Dữ Liệu UIT-ViHSD

> [!IMPORTANT]
> **Phạm vi và tính trung thực khoa học:**
> - Báo cáo này trình bày kết quả **tái lập huấn luyện tinh chỉnh đơn nhiệm (full fine-tuning reproduction)** mô hình ngôn ngữ tiền huấn luyện công khai **`uitnlp/visobert`** (Nguyen et al., EMNLP 2023) trên bộ dữ liệu chuẩn 3 lớp **UIT-ViHSD** (`CLEAN`, `OFFENSIVE`, `HATE`), thực thi trên **Google Colab Tesla T4 GPU** thông qua adapter `vitoxic_robust.adapters.visobert` của dự án `ViToxic-Robust`.
> - Nhóm **không** tiền huấn luyện lại (pre-train from scratch) ViSoBERT trên 1 GB corpus và **không** sử dụng checkpoint đã fine-tune sẵn của bên thứ ba (tổ chức `uitnlp` không công bố checkpoint fine-tuned cho ViHSD).
> - Mọi số liệu nhóm tự chạy đều gắn nhãn **`[GROUP RESULT]`**, tách biệt hoàn toàn với số liệu công bố trong bài báo (**`[LITERATURE]`**), và được xác minh độc lập bằng bộ đánh giá nghiêm ngặt `vitoxic_robust.cli evaluate`.

---

## 1. Tổng Quan Kết Quả Tái Lập

Thí nghiệm chạy đầy đủ **10 epochs** trên toàn bộ tập phân chia chính thức của UIT-ViHSD (`24,048` train / `2,672` dev / `6,680` test) với **1 seed khởi đầu (`seed=42`)**, hoàn thành trong **`904.73 giây` (~15 phút 5 giây)** trên **NVIDIA Tesla T4** với mức tiêu thụ VRAM đỉnh **`3,358.78 MB` (~3.36 GB)**.

| Tập đánh giá | Số mẫu (`n`) | Accuracy (%) | Weighted F1 (%) | Macro-F1 (%) | HATE Recall (%) | Xác minh `vitoxic_robust.cli` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dev (best checkpoint — Epoch 4)** | `2,672` | `88.81` | `88.38` | **`71.49`** | `62.59` | Khớp 100% (`PASS`) |
| **Test (`[GROUP RESULT]`, `seed=42`)** | `6,680` | **`88.52`** | **`88.01`** | **`67.66`** | **`61.19`** | Khớp 100% (`PASS`) |
| **Tham chiếu Paper (`[LITERATURE]` EMNLP 2023, Tab. 4)** | `6,680` | `88.51` | `88.31` | `68.77` | *Không công bố* | — |

**Kết luận tổng quan:**
- **Accuracy trên tập Test (`88.52%`) khớp gần như tuyệt đối với bài báo gốc (`88.51%`, `+0.01 pp`)**, và **Weighted F1 (`88.01%`)** chỉ lệch `-0.30 pp` (`88.31%`).
- **Macro-F1 đạt `67.66%` (`-1.11 pp` so với `68.77%` của paper)** — gần như trùng khít với kết quả tái lập độc lập của bài báo **ViHateT5 (Nguyen et al., 2024 — cùng phòng lab UITNLP)** trên đúng ViHSD (`67.71%` MF1, `-1.06 pp`).
- Điểm nghẽn lớn nhất nằm ở lớp thiểu số **`OFFENSIVE`** (`6.65%` tập Test, `F1 = 45.13%`), đồng thời quá trình huấn luyện bộc lộ rõ hiện tượng **overfitting sớm sau Epoch 2–4** và **quá tự tin khi đoán sai (`ECE = 0.0948`)**.

---

## 2. Thiết Lập Thực Nghiệm (Experimental Setup)

### 2.1. Quy trình tái lập & Cơ chế bảo vệ Tokenizer

```mermaid
flowchart LR
    A["UIT-ViHSD Official Splits\n(train: 24,048 | dev: 2,672 | test: 6,680)\nRaw text, no word segmentation"] --> B["NativeViSoBERTTokenizer\nSentencePiece BPE (15,000 pieces)\nFairseq ID offset (+1, vocab=15,002)\nExplicit max_length = 128"]
    B --> C["XLMRobertaForSequenceClassification\nBackbone: uitnlp/visobert (97.0M pretrained)\n+ Random 3-class Head (0.59M)\nTotal: 97,568,259 trainable params"]
    C --> D["Full Fine-tuning (10 epochs)\nAdamW lr=2e-5, eps=1e-8, wd=0.0\nLinear warmup 6% + decay, bs=40, fp16"]
    D --> E["Checkpoint Selection\nStrictly on Dev Macro-F1\n(Best: Epoch 4, Dev MF1=71.49%)"]
    E --> F["Reload best_model from Disk\nPredict Dev & Test -> CSV\nVerify via vitoxic_robust.cli evaluate"]
```

> [!NOTE]
> **Xử lý lỗi tương thích nghiêm trọng trên `transformers >= 5`:**
> Trên môi trường Google Colab (`transformers 5.24.1`), việc gọi `AutoTokenizer.from_pretrained("uitnlp/visobert")` (kể cả khi `use_fast=False`) sẽ âm thầm ép `sentencepiece.bpe.model` (thuật toán BPE) sang bộ giải mã `Unigram`, phá vỡ tách âm tiết tiếng Việt và không giới hạn `model_max_length` (do thiếu `tokenizer_config.json`). Toàn bộ thí nghiệm đã sử dụng **`NativeViSoBERTTokenizer`** (`src/vitoxic_robust/adapters/visobert/tokenizer.py`), gọi trực tiếp `sentencepiece.SentencePieceProcessor` kèm ánh xạ Fairseq ID khớp `transformers 4.20.0` (`<s>=0`, `<pad>=1`, `</s>=2`, `<unk>=3`, normal pieces `4..15000`, `<mask>=15001`) và khóa cứng `max_length <= 512`.

### 2.2. Môi trường phần cứng & phần mềm thực tế (Google Colab)

| Thành phần | Giá trị ghi nhận thực tế (`run_manifest.json`) |
| :--- | :--- |
| **Nền tảng & HĐH** | Google Colab — `Linux-6.6.159+-x86_64-with-glibc2.39` |
| **GPU / CUDA** | `NVIDIA Tesla T4` (15 GB VRAM), `CUDA 13.0` |
| **Python / PyTorch** | `Python 3.13.18` / `torch 2.14.1+cu130` |
| **Thư viện NLP** | `transformers 5.24.1`, `sentencepiece 0.2.3`, `huggingface_hub 1.33.0`, `numpy 2.4.6`, `PyYAML 6.0.4` |
| **Checkpoint & Revision** | `uitnlp/visobert` @ `80164d176be1df83c1c6ded102ae222efa10d6fb` |
| **Tokenizer SHA-256** | `sentencepiece.bpe.model` (`02aaf05cda4db99e86b7c76eba6258867ce4d043da0fed19c87a7d46c8b53a65`) |
| **Thời gian chạy & VRAM đỉnh** | `904.73 giây` (~15.1 phút, ~87s/epoch) \| Peak VRAM: `3,358.78 MB` |
| **Thời điểm chạy (UTC)** | `2026-12-13T17:18:26Z` $\rightarrow$ `2026-12-13T17:33:31Z` |

### 2.3. Đối chiếu cấu hình siêu tham số với bài báo gốc

| Tham số | Paper EMNLP 2023 (Sec. 4.1) | Cấu hình tái lập thực tế (`configs/visobert.yaml`) |
| :--- | :--- | :--- |
| **Framework** | `simpletransformers==0.63.11` | PyTorch thuần + `XLMRobertaForSequenceClassification` |
| **Tiền xử lý văn bản** | Raw text (không tách từ, giữ emoji/teencode) | `raw_text_no_word_segmentation` (giữ nguyên văn bản thô) |
| **Độ dài chuỗi tối đa (`max_length`)** | `128` | `128` |
| **Batch size hiệu dụng** | `40` | `40` (`batch_size=40`, `grad_accum=1`) |
| **Số epoch** | `10` | `10` (`602` bước tối ưu/epoch, tổng `6,020` bước) |
| **Optimizer** | `AdamW (lr=2e-5, eps=1e-8)` | `AdamW (lr=2e-5, eps=1e-8, betas=(0.9, 0.999), weight_decay=0.0)` |
| **Scheduler & Gradient Clipping** | Linear warmup (`0.06`) & decay, `max_grad_norm=1.0` | Linear warmup (`0.06` = `361` steps) & decay, `max_grad_norm=1.0` |
| **Độ chính xác tính toán** | *Không nêu tường minh* | `fp16` mixed precision (`torch.amp.autocast` + `GradScaler`) |
| **Tiêu chí chọn checkpoint** | Tốt nhất trên `dev` | Tốt nhất trên `dev Macro-F1` (`used_test_for_selection: false`) |
| **Random seed** | *Không công bố* | `42` |

**Lệnh thực thi chính xác:**

> Đường dẫn module trong lệnh thuộc bố cục mã lúc chạy. Trong repo hiện tại, mã nằm ở `repro/visobert/src/visobert/`; chạy `python -m src.visobert train` từ `repro/visobert/`.

```bash
python -m vitoxic_robust.adapters.visobert train \
  --config configs/visobert.yaml \
  --data-dir data/vihsd \
  --output-dir artifacts/runs/visobert_vihsd_gpu_repro \
  --device cuda --precision fp16 \
  --batch-size 40 --grad-accum 1 --epochs 10 \
  --lr 2e-05 --weight-decay 0.0 --warmup-ratio 0.06 \
  --max-length 128 --empty-text-policy keep_empty --seed 42
```

---

## 3. Protocol Dữ Liệu và Kiểm Toán Tập UIT-ViHSD

Toàn bộ dữ liệu được trích xuất từ bản lưu trữ chính thức `vihsd-main.zip` (repo `sonlam1102/vihsd`, SHA-256: `fe9a71bf...aef73e`) và kiểm toán tự động trước khi huấn luyện (`data_manifest.json` SHA-256: `957289eb...98816a`).

### 3.1. Nguyên tắc Protocol dữ liệu (`ViToxic-Robust`)
1. **Bảo toàn phân chia gốc:** Giữ nguyên tuyệt đối 3 tệp `train.csv`, `dev.csv`, `test.csv`; không tự ý gộp hay chia lại (no silent resplitting), không lọc trùng trên `dev`/`test`.
2. **Định danh cố định & đóng băng tập tham chiếu:** Gán `example_id` xác định theo chỉ số dòng gốc (`vihsd_{split}_{row_index:05d}`), xuất `reference_dev.csv` và `reference_test.csv` để khóa kiểm tra đầu vào/đầu ra.
3. **Không rò rỉ thông tin từ Test:** Bước kiểm toán độ dài token chỉ thực hiện trên `train` và `dev`; tập `test` hoàn toàn không tham gia huấn luyện, điều chỉnh siêu tham số hay chọn checkpoint.
4. **Quản trị dữ liệu (NLP-12):** Kiểm toán cấu trúc là bước kỹ thuật; các cờ `license_and_terms_reviewed` và `access_approved` trong `data_manifest.json` được giữ nguyên `false` (nguồn GitHub ghi *"only for research purposes"*, repo HF `uitnlp/vihsd` ở trạng thái `gated: auto`) cho đến khi nhóm ký duyệt quản trị chính thức.

### 3.2. Kết quả kiểm toán cấu trúc, phân bố nhãn và checksum từng split

| Split | Số dòng (Kỳ vọng) | `CLEAN` (`0`) | `OFFENSIVE` (`1`) | `HATE` (`2`) | Dòng rỗng | Trùng lặp trong split (exact) | SHA-256 (8 ký tự đầu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `24,048` (`24,048`) | `19,886` (82.69%) | `1,606` (6.68%) | `2,556` (10.63%) | **`2`** | `1,490` | `516a4ac1` |
| **Dev** | `2,672` (`2,672`) | `2,190` (81.96%) | `212` (7.93%) | `270` (10.10%) | `0` | `22` | `1d42bc7e` |
| **Test** | `6,680` (`6,680`) | `5,548` (83.05%) | `444` (6.65%) | `688` (10.30%) | `0` | `104` | `ba8ae9b6` |
| **Tổng** | **`33,400`** | `27,624` (82.71%) | `2,262` (6.77%) | `3,514` (10.52%) | `2` | `1,616` | — |

- **Xác minh ánh xạ nhãn:** Phân bố tập Train (`19,886 / 1,606 / 2,556`) khớp chính xác **100%** với Footnote 16 của bài báo ViSoBERT (EMNLP 2023) và Luu et al. (2021), xác nhận ánh xạ `0 → CLEAN`, `1 → OFFENSIVE`, `2 → HATE`.
- **Xử lý 2 dòng `free_text` rỗng ở tập Train:** Gồm `vihsd_train_10950` (nhãn `OFFENSIVE`) và `vihsd_train_20880` (nhãn `CLEAN`). Chính sách áp dụng là `keep_empty` (mã hóa thành `<s></s>`, giữ đủ `24,048` dòng để đồng nhất số lượng mẫu với bài báo).

### 3.3. Kiểm toán rò rỉ chéo giữa các split (Cross-Split Overlap) & Độ dài token

| Cặp split đối chiếu | Số câu trùng nguyên văn (unique) | Số câu trùng sau chuẩn hóa (unique) | Số câu **mâu thuẫn nhãn** (exact) | Số dòng bị ảnh hưởng ở split sau |
| :--- | :---: | :---: | :---: | :---: |
| **`train` vs `dev`** | `318` | `319` | `28` | `321` dòng `dev` (12.01%) |
| **`train` vs `test`** | `782` | `787` | **`79`** | **`797` dòng `test` (11.93%)** |
| **`dev` vs `test`** | `91` | `92` | `13` | `94` dòng `test` (1.41%) |

**Kiểm toán độ dài token bằng `NativeViSoBERTTokenizer` (chỉ trên `train` và `dev`):**

| Split | Min | Mean | p50 | p90 | p95 | p99 | Max | Bị cắt ở `128` | Bị cắt ở `256` | Bị cắt ở `512` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | `2` | `15.30` | `11.0` | `27.0` | `38.0` | `69.0` | **`7,250`** | `16` (`0.07%`) | `7` (`0.03%`) | `6` (`0.02%`) |
| **Dev** | `3` | `14.66` | `11.0` | `28.0` | `39.0` | `68.29` | `143` | `2` (`0.07%`) | `0` (`0.00%`) | `0` (`0.00%`) |

> **Nhận xét kỹ thuật:** Tập Train có bình luận dài tới `7,250` tokens (vượt xa giới hạn kiến trúc `512` của ViSoBERT), khẳng định việc khóa tường minh `max_length` trong `NativeViSoBERTTokenizer` là bắt buộc để tránh lỗi tràn chỉ số `position_embeddings`. Ở mức `max_length = 128` theo bài báo, tỷ lệ bị cắt chuỗi cực nhỏ (**`0.07%`** trên cả `train` và `dev`).

---

## 4. Bảng Kết Quả Đối Chiếu Với Bài Báo Gốc (`[GROUP RESULT]` vs `[LITERATURE]`)

Toàn bộ kết quả trên tập Test UIT-ViHSD (`n = 6,680`, văn bản thô — raw text):

| Loại kết quả | Mô hình & Nguồn | Framework / Cấu hình chính | Acc (%) | WF1 (%) | MF1 (%) | HATE Recall (%) | $\Delta$ MF1 vs Paper |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`[GROUP RESULT]`** | **ViSoBERT (Nhóm tái lập — `seed=42`, best ep=4)** | PyTorch 2.14 + `NativeViSoBERTTokenizer`, `fp16`, `bs=40`, `len=128`, `10 ep` | **`88.52`** | **`88.01`** | **`67.66`** | **`61.19`** | **`-1.11 pp`** |
| **`[LITERATURE]`** | **ViSoBERT (Nguyen et al., EMNLP 2023, Tab. 4)** | `simpletransformers 0.63.11`, `bs=40`, `len=128`, `10 ep`, seed không công bố | `88.51` | `88.31` | **`68.77`** *(Tab. 7: 68.74)* | *N/A* | — |
| **`[LITERATURE]`** | **ViSoBERT tái lập bởi ViHateT5 (Nguyen, 2024, Tab. 3)** | `bs=16`, `len=256`, `4 ep` | `88.17` | `87.86` | `67.71` | *N/A* | `-1.06 pp` |
| `[LITERATURE]` | TwHIN-BERT-Large (EMNLP 2023, Tab. 4 — #2 paper) | `550M` params, `simpletransformers 0.63.11` | `87.23` | `86.78` | `65.23` | *N/A* | `-3.54 pp` |
| `[LITERATURE]` | PhoBERT-Large (EMNLP 2023, Tab. 4) | `370M` params, raw text | `87.32` | `86.98` | `65.14` | *N/A* | `-3.63 pp` |
| `[LITERATURE]` | XLM-R-Large (EMNLP 2023, Tab. 4) | `550M` params, raw text | `87.15` | `86.86` | `65.13` | *N/A* | `-3.64 pp` |
| `[LITERATURE]` | PhoBERT-Base (EMNLP 2023, Tab. 4) | `135M` params, raw text | `87.12` | `86.81` | `65.01` | *N/A* | `-3.76 pp` |
| `[LITERATURE]` | XLM-R-Base (EMNLP 2023, Tab. 4) | `270M` params, raw text | `86.36` | `86.08` | `63.39` | *N/A* | `-5.38 pp` |

**Đánh giá vị thế kết quả tái lập:**
- Mặc dù thấp hơn `1.11 pp` so với mốc đỉnh in trong Table 4 (`68.77%`), kết quả tái lập của nhóm (`67.66%` MF1, `88.52%` Acc) vẫn **vượt xa toàn bộ 12 mô hình baseline còn lại trong Table 4** (cao hơn mô hình đứng thứ hai là `TwHIN-BERT-Large` 550M tham số tới **`+2.43 pp` MF1** và cao hơn `PhoBERT-Base` tới **`+2.65 pp` MF1**), đồng thời khẳng định tính hiệu quả của ViSoBERT trên tiếng Việt mạng xã hội.

---

## 5. Tiến Trình Huấn Luyện Đơn Nhiệm (10 Epochs) và Kết Quả Từng Lớp

### 5.1. Diễn biến huấn luyện qua 10 Epochs (`train_history.json`)

| Epoch | Thời gian (s) | Train Loss | Dev Loss | Dev MF1 (%) | Dev WF1 (%) | Dev Acc (%) | Dev HATE Recall (%) | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **01** | `91.7` | `0.3896` | **`0.3284`** | `65.14` | `86.28` | `87.24` | `36.67` | Best *(Dev Loss thấp nhất)* |
| **02** | `87.8` | `0.2194` | `0.3404` | `70.19` | `87.99` | `88.66` | `61.11` | Best *(MF1 tăng mạnh +5.05 pp)* |
| **03** | `87.3` | `0.1181` | `0.4275` | `70.67` | `88.18` | `88.51` | `62.22` | Best |
| **04** | `87.3` | `0.0613` | `0.5999` | **`71.49`** | **`88.38`** | **`88.81`** | `62.59` | **BEST CHECKPOINT (chọn lưu)** |
| **05** | `86.9` | `0.0399` | `0.6023` | `70.80` | `88.15` | `88.40` | `64.07` | Bão hòa |
| **06** | `87.0` | `0.0300` | `0.6556` | `70.45` | `88.12` | `88.51` | **`65.93`** | Bão hòa |
| **07** | `87.8` | `0.0226` | `0.6911` | `71.18` | `88.34` | `88.66` | `64.44` | Bão hòa |
| **08** | `87.2` | `0.0173` | `0.7607` | `70.96` | `88.29` | `88.77` | `61.48` | Overfit nặng |
| **09** | `86.8` | `0.0137` | `0.7663` | `70.97` | `88.35` | `88.66` | `64.44` | Overfit nặng |
| **10** | `86.3` | **`0.0113`** | `0.7995` | `70.58` | `88.27` | `88.73` | `64.44` | Overfit nặng |

**Nhận xét động học huấn luyện:**
- **Hội tụ nhanh ở 2 epoch đầu:** `Dev MF1` nhảy từ `65.14%` (Ep 1) lên `70.19%` (Ep 2) và đạt đỉnh `71.49%` tại **Epoch 4**; sau Epoch 4 không có thêm cải thiện trên Dev.
- **Tín hiệu overfitting rõ rệt:** `train_loss` lao dốc từ `0.3896` xuống `0.0113` (gần bằng 0), trong khi `dev_loss` đạt đáy ngay ở Epoch 1 (`0.3284`) rồi tăng liên tục lên `0.5999` (Ep 4) và `0.7995` (Ep 10 — tăng `2.43×`). Đây là hệ quả điển hình của việc fine-tune 10 epochs với `weight_decay = 0.0` và không dùng label smoothing.

### 5.2. Kết quả chi tiết từng lớp trên Dev và Test (Checkpoint Epoch 4)

| Lớp | Dev Support | Dev P (%) | Dev R (%) | Dev F1 (%) | Test Support | Test P (%) | Test R (%) | Test F1 (%) | Chênh lệch Dev $\rightarrow$ Test (F1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CLEAN`** | `2,190` | `93.29` | `95.89` | `94.57` | `5,548` | `93.21` | `95.82` | **`94.50`** | `-0.07 pp` *(rất ổn định)* |
| **`OFFENSIVE`** | `212` | `68.87` | `49.06` | `57.30` | `444` | `52.38` | `39.64` | **`45.13`** | **`-12.17 pp` *(sụt mạnh)*** |
| **`HATE`** | `270` | `62.59` | `62.59` | `62.59` | `688` | `65.68` | `61.19` | **`63.36`** | `+0.77 pp` *(ổn định)* |
| **Macro Avg / Total** | `2,672` | — | — | **`71.49`** | `6,680` | — | — | **`67.66`** | **`-3.83 pp`** |

### 5.3. Ma trận nhầm lẫn và Phân tích lỗi / Hiệu chuẩn xác suất trên Test (`n = 6,680`)

**Ma trận nhầm lẫn trên Dev (`n = 2,672`):**

| Gold \ Pred | `CLEAN` | `OFFENSIVE` | `HATE` |
| :--- | :---: | :---: | :---: |
| **`CLEAN`** | **2,100** | 29 | 61 |
| **`OFFENSIVE`** | 68 | **104** | 40 |
| **`HATE`** | 83 | 18 | **169** |

**Ma trận nhầm lẫn trên Test (`n = 6,680`):**

| Gold \ Pred | `CLEAN` | `OFFENSIVE` | `HATE` |
| :--- | :---: | :---: | :---: |
| **`CLEAN`** | **5,316** | 103 | 129 |
| **`OFFENSIVE`** | 177 | **176** | 91 |
| **`HATE`** | 210 | 57 | **421** |

**Phân tích phân bố lỗi và độ hiệu chuẩn (Calibration) trên Test:**
- Tổng số mẫu dự đoán sai: **`767 / 6,680` (`11.48%`)**.
- Mô hình dự đoán **dư lớp `CLEAN`** (`5,703` vs `5,548` thật) và **thiếu mạnh lớp `OFFENSIVE`** (`336` vs `444` thật, thiếu `24.3%`).
- **Độ hiệu chuẩn kém (Overconfidence):** `10-bin ECE = 0.0948`. Độ tự tin trung bình trên mẫu đúng là `0.9884`, nhưng trên mẫu đoán **sai** vẫn lên tới **`0.9139`** — có **`565 / 767` lỗi (`73.7%` tổng số lỗi)** mà mô hình tự tin `≥ 90%`.
- **Thứ tự 6 cặp nhầm lẫn lớn nhất:**
  1. `HATE → CLEAN`: **`210` mẫu (`27.4%` tổng lỗi)**, trong đó `176` mẫu tự tin `≥ 0.90` *(nguy hiểm nhất về mặt bỏ lọt ngôn từ thù ghét)*.
  2. `OFFENSIVE → CLEAN`: **`177` mẫu (`23.1%`)**, `148` mẫu tự tin `≥ 0.90`.
  3. `CLEAN → HATE`: **`129` mẫu (`16.8%`)**, `90` mẫu tự tin `≥ 0.90`.
  4. `CLEAN → OFFENSIVE`: **`103` mẫu (`13.4%`)**, `67` mẫu tự tin `≥ 0.90`.
  5. `OFFENSIVE → HATE`: **`91` mẫu (`11.9%`)**, `54` mẫu tự tin `≥ 0.90`.
  6. `HATE → OFFENSIVE`: **`57` mẫu (`7.4%`)**, `30` mẫu tự tin `≥ 0.90`.

---

## 6. Phân Tích Nguyên Nhân Chênh Lệch (`Δ MF1 = -1.11 pp`) và Các Lát Cắt Dữ Liệu Sâu

### 6.1. Bốn nguyên nhân giải thích mức chênh lệch `-1.11 pp` so với bài báo gốc

1. **Bản chất toán học của Macro-F1 trên phân bố cực lệch (`OFFENSIVE` chỉ 6.65%):**
   - Trong khi `Accuracy` (`88.52%` vs `88.51%`) và `Weighted F1` (`88.01%` vs `88.31%`) bị chi phối ~83% bởi lớp `CLEAN`, thì `Macro-F1` gán trọng số **1/3 (33.33%)** cho riêng `OFFENSIVE` dù lớp này chỉ có `444` mẫu Test.
   - Chỉ cần biến động khoảng **~15–18 mẫu `OFFENSIVE`** (~`0.25%` tập Test) là `F1_OFFENSIVE` thay đổi `±3.3 pp`, làm `MF1` toàn cục lệch `±1.1 pp` trong khi `Accuracy` gần như đứng yên.
2. **Thiếu random seed trong bài báo gốc & phương sai trên 1 seed (`seed=42`):**
   - Bài báo EMNLP 2023 không công bố random seed, không báo cáo `mean ± std`, và không phát hành mã nguồn fine-tuning.
   - Với chỉ `212` mẫu `OFFENSIVE` trên Dev và `444` mẫu trên Test, thay đổi thứ tự shuffle batch và khởi tạo ngẫu nhiên tầng `XLMRobertaClassificationHead` thường gây dao động tự nhiên `±0.5 – 1.2 pp` trên `MF1`. Việc nhóm ViHateT5 (Nguyen, 2024) cũng tái lập ra `67.71%` (`-1.06 pp`) xác nhận đây là **Reproducibility Gap** đặc trưng của benchmark UIT-ViHSD chứ không phải lỗi cài đặt.
3. **Overfitting vào lớp `OFFENSIVE` trên Dev tại Epoch 4:**
   - Do bám đúng mặc định `weight_decay = 0.0` của `simpletransformers 0.63.11`, `dev_loss` tăng gần gấp đôi tại Epoch 4 (`0.5999` vs `0.3284` ở Epoch 1). Lớp `OFFENSIVE` đạt đỉnh cao trên 212 mẫu Dev (`57.30%` F1) nhưng tụt mạnh `-12.17 pp` khi sang 444 mẫu Test (`45.13%` F1), trực tiếp kéo `Test MF1` xuống `67.66%`.
4. **Khác biệt framework, precision và lịch đánh giá checkpoint:**
   - Lần chạy trên Colab T4 sử dụng `PyTorch 2.14.1+cu130` + `fp16` mixed precision (`GradScaler`) và đánh giá checkpoint ở cuối mỗi epoch (`602` steps/lần), khác với môi trường `simpletransformers 0.63.11` (`PyTorch 1.x`, `transformers 4.20.0`, có thể đánh giá giữa epoch theo bước và dùng RNG/precision khác).

### 6.2. Phân tích tác động của trùng lặp chéo (`train ∩ test`) lên kết quả Test

| Lát cắt tập Test (`n = 6,680`) | Số mẫu | Acc (%) | WF1 (%) | MF1 (%) | HATE Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Toàn bộ tập Test | `6,680` | `88.52` | `88.01` | `67.66` | `61.19` |
| **Mẫu chưa từng thấy trong Train (Non-overlap)** | `5,883` | `88.22` | `87.63` | **`67.67`** | `61.40` |
| Trùng nguyên văn Train & **cùng nhãn** | `712` | **`100.00`** | **`100.00`** | **`100.00`** | **`100.00`** |
| Trùng nguyên văn Train & **mâu thuẫn nhãn** | `85` | **`12.94`** | **`13.66`** | **`10.30`** | **`5.26`** |

- Do `train_loss` giảm sâu (`0.0613`), mô hình **ghi nhớ tuyệt đối `100%`** `712` mẫu trùng nhãn nhưng đồng thời **đoán sai tới `87.06%`** trên `85` mẫu trùng câu bị gán nhãn khác (nhiễu gán nhãn nội tại của ViHSD). Hai hiệu ứng đối nghịch này gần như triệt tiêu nhau nên `MF1` trên tập sạch chưa từng thấy (`67.67%`) bằng với toàn tập Test (`67.66%`).

### 6.3. Phân tích hiệu năng theo độ dài bình luận (Liên hệ định hướng `ViToxic-Robust`)

| Nhóm độ dài bình luận trên Test | Số mẫu | Acc (%) | WF1 (%) | MF1 (%) | HATE Recall (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Ngắn (`≤ 5 từ`) | `2,071` | `93.43` | `93.29` | **`74.22`** | `59.52` |
| Trung bình (`6–15 từ`) | `3,290` | `88.36` | `87.78` | **`64.20`** | `59.01` |
| Dài (`16–40 từ`) | `1,105` | `81.54` | `80.33` | **`60.98`** | `60.42` |
| Rất dài (`> 40 từ`) | `214` | `79.44` | `78.59` | **`61.51`** | `72.84` |

- Khi bình luận dài hơn (`16–40 từ`), **`Macro-F1` giảm tới `-13.24 pp`** so với câu ngắn (`74.22% → 60.98%`). Nguyên nhân là bình luận dài trên mạng xã hội thường chứa nhiều vế pha trộn giữa nội dung bình thường, chửi thề và công kích, khiến mô hình phân loại đơn nhãn cấp bình luận khó tách bạch `OFFENSIVE` và `HATE` — đây là bằng chứng thực nghiệm rõ ràng ủng hộ hướng tiếp cận **dự đoán có cấu trúc cấp sự kiện + bằng chứng dual-span (Trigger/Context)** của `ViToxic-DualSense`.

---

## 7. Khuyến Nghị Thực Nghiệm Tiếp Theo

1. **Chạy đa seed (`SEEDS = [42, 123, 2024]`)** trên cùng notebook Colab T4 để báo cáo `mean ± std` đúng yêu cầu giao thức `NLP-00` và xác định khoảng dao động thực sự của `Test MF1` quanh mốc `68.77%`.
2. **Kiểm chứng ảnh hưởng của `fp16`:** Chạy thêm 1 lần với `PRECISION = "fp32"` trên cùng `seed=42` để đo trực tiếp mức đóng góp của mixed precision vào độ lệch `-1.11 pp`.
3. **Thí nghiệm cải tiến (tách riêng khỏi mốc tái lập gốc):** Thử `WEIGHT_DECAY = 0.01` và/hoặc temperature scaling sau huấn luyện nhằm hạ `dev_loss` và giảm `ECE` (`0.0948`), cải thiện khả năng tổng quát hóa ở lớp `OFFENSIVE` và nâng `HATE Recall` (`61.19%`).

---

## 8. Nguồn Bằng Chứng Lưu Trữ

- **Kho artifact chạy GPU đầy đủ:** `visobert_vihsd_gpu_repro_artifacts.zip` (`summary.json`, `run_manifest.json`, `train_history.json`, `train.log`, `predictions_{dev,test}.csv`, `probabilities_{dev,test}.csv`, `eval_{dev,test}/metrics.{json,csv}`, `cli_verify_{dev,test}/metrics.{json,csv}`, `data/data_manifest.json`, `data/vihsd/audit_report.json`).
- **Mã nguồn adapter & cấu hình trong `ViToxic-Robust`:** `repro/visobert/src/visobert/`, `repro/visobert/configs/visobert.yaml`, `notebooks/visobert_vihsd_gpu_reproduction.ipynb`.
- **Tài liệu tham chiếu:** Nguyen et al. (2023), *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing* (EMNLP 2023); Luu et al. (2021), *A Large-Scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts* (IEA/AIE 2021); Nguyen (2024), *ViHateT5*.
