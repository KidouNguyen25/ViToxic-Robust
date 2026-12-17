# Báo cáo tái lập ba paper về phát hiện ngôn từ độc hại tiếng Việt: ViHOS, ViSoBERT, ViHateT5

Dự án: ViToxic-Robust (INT3406). Ngày cập nhật: 16/12/2026.
Phạm vi: mô tả chi tiết cách tái lập, đối chiếu số liệu với paper gốc, tách bạch số liệu của paper, của đồng đội và của bản tự chạy. Phần 10 mô tả việc xây dựng từng mô hình (kiến trúc, đầu vào/ra, huấn luyện, suy luận). Phần 11 phân tích chất lượng (chỉ số theo lớp, ma trận nhầm lẫn, hội tụ, hiệu chuẩn, phân tích lỗi).

> **Quy ước nhãn số liệu.** `[PAPER]` lấy từ bài báo gốc. `[TEAM]` do đồng đội chạy (thư mục `repro/vihos`, `repro/visobert`, `repro/vihate5`). `[SOLO]` do bản tái lập độc lập trong `repro/solo/`.

---

## 1. Tổng quan

| Paper | Bài toán | Dữ liệu | Số công bố (test) | Bản `[TEAM]` | Bản `[SOLO]` |
|---|---|---|---|---|---|
| ViHOS (EACL 2023) | Tìm span thù ghét/xúc phạm (gán nhãn chuỗi BIO) | ViHOS, 8,844/1,106/1,106 | Char-F1: XLM-R Large 0.7770, PhoBERT Large 0.7716 | PhoBERT-base-v2 0.8282, XLM-R base 0.8120, BiLSTM-CRF 0.7647 (1 seed) | All: XLM-R large 0.8257, PhoBERT base 0.8132, XLM-R base 0.8097, PhoBERT large 0.8090 (3 seed) |
| ViSoBERT (EMNLP 2023) | Phân loại 3 lớp ViHSD | ViHSD, 24,048/2,672/6,680 | Macro-F1 68.77 | 67.66 (seed 42, Colab T4) | 68.29 ± 0.42 (3 seed) |
| ViHateT5 (Findings ACL 2024) | Phân loại 3 lớp ViHSD bằng text-to-text | ViHSD | Macro-F1 68.67 (đa nhiệm) | 68.67 (đa nhiệm, chạy lại); 67.98 (đơn nhiệm) | 68.96 (đa nhiệm, 1 seed); 66.53 ± 0.20 (đơn nhiệm, 3 seed) |

Ba kết luận ngắn, đã có bằng chứng:
1. ViSoBERT tái lập tốt (`[SOLO]` 68.29 ± 0.42 so với 68.77; `[TEAM]` 67.66). ViHateT5 đa nhiệm khớp (68.96 so với 68.67). ViHateT5 đơn nhiệm `[SOLO]` 66.53 ± 0.20 thấp hơn `[TEAM]` 67.98.
2. Số ViHOS của `[TEAM]` không so sánh trực tiếp được với paper ở cột All (xem mục 3.6), chỉ so sánh được ở Single và Multiple.
3. Tài liệu `vihos_phan_tich_ky_thuat-v3.pdf` chứa bảng điểm không khớp Table 5 của paper (mục 3.7). Cần sửa trước khi trích dẫn.

---

## 2. Nguyên tắc tái lập chung

- Giữ nguyên split chính thức của từng bộ dữ liệu. Không chia lại, không lọc trùng trên dev/test.
- Chọn checkpoint chỉ theo dev. Test chấm một lần sau khi chốt mô hình.
- Ghi seed, phiên bản thư viện, phần cứng, độ chính xác số học (fp32/fp16/bf16).
- Báo cáo riêng mọi sai lệch so với recipe của paper (mục "Sai lệch" trong từng phần).
- Số liệu paper, đồng đội và tự chạy luôn nằm ở các cột riêng.

---

## 3. ViHOS: phát hiện span thù ghét và xúc phạm

### 3.1. Paper gốc
Hoang et al., *ViHOS: Hate Speech Spans Detection for Vietnamese*, EACL 2023 (arXiv 2301.10186).

- **Dữ liệu.** 11,056 bình luận, khoảng 26k span gán thủ công, kế thừa từ ViHSD. Lấy 5,528 bình luận HATE/OFFENSIVE (sau loại trùng) và thêm 5,528 bình luận CLEAN theo tỷ lệ 1:1. Sau gán nhãn: 5,360 bình luận có span, 5,696 không có span. Chia 8:1:1 thành 8,844/1,106/1,106.
- **Gán nhãn.** Công cụ LightTag, mức ký tự, 3 pha. Độ đồng thuận dùng F1 (0.8585 ở pha cuối) thay cho Kappa vì nhãn O áp đảo ở mức ký tự.
- **Mô hình.** BiLSTM-CRF với PhoW2V, XLM-R (Base, Large) trên âm tiết, PhoBERT (Base, Large) trên từ (VnCoreNLP).
- **Thiết lập huấn luyện.** `simpletransformers` 0.63.3, Adam, lr 2e-5, batch 8, 10 epoch. BiLSTM-CRF: Adam lr 0.001, batch 64, hidden 60, embedding 100, dropout [0.1, 0.1], 10 epoch. GPU Tesla P100. Kết quả là trung bình hơn 10 lần chạy với seed khác nhau.
- **Metric.** F1 mức ký tự theo từng bình luận, lấy trung bình (kiểu SemEval-2021 Task 5). Báo cáo trên ba tập con: Single span, Multiple spans, All spans (toàn bộ test).

### 3.2. Kết quả công bố `[PAPER]` (Table 5, test)

| Mô hình | Mức | Single F1 | Multi F1 | All F1 |
|---|---|---:|---:|---:|
| BiLSTM-CRF + PhoW2V | Âm tiết | 0.4329 | 0.5068 | 0.7453 |
| XLM-R Base | Âm tiết | 0.7203 | 0.7327 | 0.7467 |
| XLM-R Large | Âm tiết | 0.7214 | 0.7357 | 0.7770 |
| BiLSTM-CRF + PhoW2V | Từ | 0.3594 | 0.4013 | 0.7036 |
| PhoBERT Base | Từ | 0.7016 | 0.7092 | 0.7569 |
| PhoBERT Large | Từ | 0.7067 | 0.7321 | 0.7716 |

Ablation của paper (Table 4): bỏ 5,528 bình luận CLEAN thêm vào làm F1 giảm trung bình 0.1002 ± 0.0210 (PhoBERT Large còn 0.6867).

### 3.3. Dữ liệu và kiểm toán
Nguồn: `github.com/phusroyal/ViHOS` (commit `fe31c4b`). Thống kê kiểm tra lại khớp Table 2 và 3 của paper:

| Split | Bình luận | Sạch | Single | Multi |
|---|---:|---:|---:|---:|
| train | 8,844 | 4,552 (51.47%) | 1,970 (22.27%) | 2,322 (26.26%) |
| dev | 1,106 | 569 (51.45%) | 229 (20.71%) | 308 (27.85%) |
| test | 1,106 | 575 (51.99%) | 235 (21.25%) | 296 (26.76%) |

Phân bố nhãn BIO test mức âm tiết: O 81.77%, B-T 9.09%, I-T 9.14%.

**Điểm kỹ thuật quan trọng khi tái lập (đã kiểm chứng bằng code):**
- Chỉ số Single/Multi chia theo số nhãn `B-T` ở mức **âm tiết** (kể cả khi mô hình chạy mức từ). Cách này cho đúng 229/308 (dev) và 235/296 (test) như paper.
- Tệp BIO không chứa vị trí ký tự. Muốn tính F1 mức ký tự phải ánh xạ token về văn bản gốc.
- Span vàng trong `index_spans` giữ khoảng trắng nằm giữa hai token cùng một span (`B-T` rồi `I-T`), và bỏ dấu câu ở biên token (`. , ! ? ; :`). Với quy tắc này, chuyển nhãn vàng ngược về ký tự đạt F1 = 0.9959 (âm tiết) và 0.9875 (từ) trên test. Không có quy tắc này, trần chỉ đạt 0.966. Đây là **trần oracle** của phép ánh xạ, cần ghi kèm mọi kết quả.
- Mức từ: tệp BIO đã tách từ bằng VnCoreNLP, không cần cài VnCoreNLP.

### 3.4. So sánh thiết lập: paper, đồng đội, tự chạy

| Hạng mục | `[PAPER]` | `[TEAM]` (NLP-34) | `[SOLO]` |
|---|---|---|---|
| Framework | simpletransformers 0.63.3 | PyTorch 2.14, Transformers 5.24 | PyTorch + Transformers (Kaggle) |
| PhoBERT | `phobert-base`, `phobert-large` | `phobert-base-v2` | `phobert-base`, `phobert-large` (bản gốc của paper) |
| XLM-R | base, large | base | base, large |
| Optimizer | Adam, lr 2e-5 | AdamW, lr 2e-5, wd 0.01, warmup 0.1 | AdamW, lr 2e-5, wd 0, warmup 0.06 (mặc định simpletransformers) |
| Batch | 8 | PhoBERT 16, XLM-R 8 | 8 |
| Epoch | 10 | tối đa 10, early stop (patience 3) | 10 cố định |
| Chọn mô hình | không nêu | dev All Char-F1 | báo cả epoch cuối và epoch tốt nhất theo dev |
| BiLSTM-CRF | hidden 60, dropout 0.1, PhoW2V | hidden 256, 2 lớp, dropout 0.3, 30 epoch, embedding ngẫu nhiên | hidden 60, dropout 0.1, 10 epoch, embedding ngẫu nhiên (không có PhoW2V) |
| Seed | trung bình hơn 10 lần | 1 (seed 42) | 3 (42, 123, 2024); Large: 3 |
| Max length | không nêu | 256 | 256 |
| GPU | P100 | T4 | T4 |

### 3.5. Kết quả bản đồng đội `[TEAM]` (test, seed 42, chọn theo dev)

| Mô hình | Single F1 | Multi F1 | Span-only F1 | Clean F1 | All F1 | Peak VRAM train |
|---|---:|---:|---:|---:|---:|---:|
| PhoBERT-base-v2 (từ) | 0.7066 | 0.7362 | 0.7231 | 0.9252 | 0.8282 | 5,428 MB |
| XLM-R base (âm tiết) | 0.7003 | 0.7144 | 0.7082 | 0.9078 | 0.8120 | 7,395 MB |
| BiLSTM-CRF (âm tiết, embedding ngẫu nhiên) | 0.5627 | 0.6401 | 0.6059 | 0.9113 | 0.7647 | 2,160 MB |

### 3.6. Vì sao cột All không so sánh trực tiếp được
Trên test có 575/1,106 bình luận sạch (51.99%). Với F1 = 1 khi dự đoán và đáp án cùng rỗng, All F1 là trung bình có trọng số của Clean F1 và Span-only F1. Với `[TEAM]`, Clean F1 là 0.91 đến 0.93 và Span-only F1 là 0.61 đến 0.72, nên All đạt 0.76 đến 0.83.

Điều này suy ra Clean F1 ngầm định của paper khoảng 0.76 đến 0.82 nếu paper dùng cùng quy ước, vì Single/Multi của paper (0.70 đến 0.73) gần với Span-only. Paper không mô tả cách xử lý bình luận sạch, nên đây là **giả thuyết cần xác nhận**, chưa phải kết luận.
Khuyến nghị: so sánh với paper chủ yếu bằng Single và Multi. Cột All dùng để so các bản chạy của nhóm với nhau.

Kết quả Single/Multi của `[TEAM]` (PhoBERT 0.7066/0.7362; XLM-R base 0.7003/0.7144) gần paper (PhoBERT Base 0.7016/0.7092; XLM-R Base 0.7203/0.7327): lệch trong khoảng -0.02 đến +0.03.

### 3.7. Kết quả bản tự chạy `[SOLO]`

Chạy trên Kaggle (T4), mã tại `repro/solo/vihos/vihos_repro.py`, kết quả thô tại `repro/solo/vihos/results/`. Trung bình ± độ lệch chuẩn trên 3 seed (42, 123, 2024), test, mô hình **epoch cuối** (10).

| Mô hình | Single F1 | Multi F1 | Span-only F1 | Clean F1 | All F1 |
|---|---:|---:|---:|---:|---:|
| BiLSTM-CRF âm tiết | 0.5549 ± 0.0144 | 0.6230 ± 0.0187 | 0.5929 ± 0.0166 | 0.9177 ± 0.0157 | 0.7617 ± 0.0012 |
| BiLSTM-CRF từ | 0.6080 ± 0.0184 | 0.6297 ± 0.0150 | 0.6201 ± 0.0160 | 0.8794 ± 0.0362 | 0.7549 ± 0.0139 |
| XLM-R base | 0.6966 ± 0.0086 | 0.7177 ± 0.0017 | 0.7084 ± 0.0044 | 0.9032 ± 0.0088 | 0.8097 ± 0.0025 |
| XLM-R large | 0.7163 ± 0.0045 | 0.7372 ± 0.0040 | 0.7280 ± 0.0015 | 0.9159 ± 0.0036 | 0.8257 ± 0.0026 |
| PhoBERT base | 0.6949 ± 0.0112 | 0.7074 ± 0.0011 | 0.7019 ± 0.0045 | 0.9159 ± 0.0040 | 0.8132 ± 0.0009 |
| PhoBERT large | 0.6855 ± 0.0094 | 0.7093 ± 0.0053 | 0.6987 ± 0.0059 | 0.9107 ± 0.0086 | 0.8090 ± 0.0046 |

**Đối chiếu với paper (Single / Multi).**

| Mô hình | `[PAPER]` | `[SOLO]` | Chênh |
|---|---|---|---|
| XLM-R large | 0.7214 / 0.7357 | 0.7163 / 0.7372 | -0.005 / +0.002 |
| XLM-R base | 0.7203 / 0.7327 | 0.6966 / 0.7177 | -0.024 / -0.015 |
| PhoBERT base | 0.7016 / 0.7092 | 0.6949 / 0.7074 | -0.007 / -0.002 |
| PhoBERT large | 0.7067 / 0.7321 | 0.6855 / 0.7093 | -0.021 / -0.023 |
| BiLSTM-CRF âm tiết | 0.4329 / 0.5068 | 0.5549 / 0.6230 | +0.122 / +0.116 |
| BiLSTM-CRF từ | 0.3594 / 0.4013 | 0.6080 / 0.6297 | +0.249 / +0.228 |

Nhận xét:
- **XLM-R large và PhoBERT base tái lập tốt**: lệch Single/Multi tối đa 0.007. XLM-R base thấp hơn 0.015 đến 0.024, lớn hơn độ lệch giữa các seed; chưa rõ nguyên nhân (khác biệt scheduler hoặc tokenizer so với simpletransformers là khả năng).
- Thứ hạng XLM-R giống paper: XLM-R large tốt nhất, hơn XLM-R base; PhoBERT base và XLM-R base gần nhau.
- **PhoBERT large không tái lập được lợi thế của paper.** Single/Multi thấp hơn paper 0.021 đến 0.023, lớn hơn độ lệch giữa các seed. So với PhoBERT base của bản này, Single và All còn thấp hơn một chút (chênh nằm trong khoảng một độ lệch chuẩn), trong khi paper cho PhoBERT large cao hơn base. Chưa rõ nguyên nhân.
- **BiLSTM-CRF cao hơn paper rất nhiều dù không có PhoW2V.** Đây không phải tái lập thành công mà là dấu hiệu khác biệt chưa giải thích được (metric trên tập span của paper, hoặc cách huấn luyện BiLSTM của paper yếu hơn). Không dùng số BiLSTM để so với paper.
- All F1 cao hơn paper ở mọi mô hình (XLM-R large 0.8257 so với 0.7770, PhoBERT large 0.8090 so với 0.7716), do quy ước bình luận sạch (mục 3.6).
- Epoch cuối so với epoch tốt nhất theo dev: chênh All F1 nhỏ (XLM-R large 0.8257 so với 0.8258; base 0.8097 so với 0.8077; PhoBERT large 0.8090 so với 0.8098).
- So với `[TEAM]` (1 seed): XLM-R base All 0.8097 ± 0.0025 so với 0.8120; BiLSTM âm tiết 0.7617 so với 0.7647. Nằm trong biên độ.

**Chi phí.** XLM-R base khoảng 1,690 s mỗi seed, VRAM đỉnh 5.3 GB, 277,455,363 tham số. XLM-R large khoảng 3,460 s mỗi seed, VRAM đỉnh 10.8 GB, 558,843,907 tham số. PhoBERT base khoảng 1,050 s, 3.1 GB, 134,409,987 tham số. PhoBERT large khoảng 2,450 s, 8.3 GB, 368,116,739 tham số. BiLSTM-CRF khoảng 110 s, 1,226,738 (âm tiết) và 1,332,938 (từ) tham số; không khớp PhoW2V nào (`phow2v_hits = 0`).
PhoBERT large lần đầu lỗi 403 (chưa được cấp quyền `vinai/phobert-large`), đã chạy lại sau khi cấp quyền.

### 3.8. Phát hiện về tài liệu phân tích kỹ thuật
`vihos_phan_tich_ky_thuat-v3.pdf` có bảng điểm khác Table 5 của paper:

| Ô | Trong PDF | Paper (Table 5) |
|---|---:|---:|
| BiLSTM-CRF, Single | 0.6845 | 0.4329 |
| BiLSTM-CRF, Multiple | 0.6312 | 0.5068 |
| PhoBERT Large, Single | 0.7351 | 0.7067 |
| PhoBERT Large, Multiple | 0.7124 | 0.7321 |
| XLM-R Large, Single | 0.7468 | 0.7214 |
| XLM-R Large, Multiple | 0.7089 | 0.7357 |
| All (BiLSTM / PhoBERT L / XLM-R L) | 0.7180 / 0.7736 / 0.7770 | 0.7453 / 0.7716 / 0.7770 |

Ngoài ra PDF nói quy tắc subword (mảnh đầu nhận B, mảnh sau nhận I). Paper không mô tả quy tắc này; mô tả mức ký tự của paper chỉ nói gán IOB cho ký tự. Phần còn lại (số bình luận, 1:1, F1 đồng thuận 0.8585, công thức Char-F1, nhóm lỗi 27 đến 29% do ranh giới) khớp paper. Khuyến nghị thay bảng bằng Table 5 và bỏ hoặc đánh dấu phần quy tắc subword là giả định.

### 3.9. Sai lệch so với paper (tổng hợp)
1. `[TEAM]` dùng `phobert-base-v2`, không phải `phobert-base`.
2. BiLSTM-CRF không nạp được PhoW2V ở cả `[TEAM]` và `[SOLO]` (embedding ngẫu nhiên), nên số BiLSTM-CRF không so sánh được với paper.
3. Paper trung bình hơn 10 lần chạy; `[TEAM]` 1 seed, `[SOLO]` 3 seed.
4. Không dùng simpletransformers; scheduler và warmup có thể khác.
5. Quy ước bình luận sạch ở cột All chưa xác nhận (mục 3.6).
6. Notebook gốc của tác giả không chạy được nguyên bản: phụ thuộc TF 1.15/Keras 2.2.4, sai kích thước lớp tuyến tính cho `phobert-large` (1024 so với 768), đọc sai tên cột CSV, cắt `max_len` 64/10 không căn với subword, và tính macro-F1 cả token padding.

---

## 4. ViSoBERT trên ViHSD

### 4.1. Paper gốc
Nguyen et al., *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*, EMNLP 2023. Bảng 4: ViHSD test Acc 88.51, Weighted-F1 88.31, Macro-F1 68.77.

### 4.2. Thiết lập tái lập

| Hạng mục | `[PAPER]` | `[TEAM]` | `[SOLO]` (notebook Colab) |
|---|---|---|---|
| Checkpoint | `uitnlp/visobert` | `uitnlp/visobert`, 97,568,259 tham số | `uitnlp/visobert` |
| Framework | simpletransformers 0.63.11 | PyTorch 2.14, Transformers 5.24 | PyTorch, Transformers 4.46.3 |
| Tokenizer | không nêu | `NativeViSoBERTTokenizer` (sentencepiece trực tiếp) | `XLMRobertaTokenizer` (slow, giữ BPE) |
| Max length | 128 | 128 | 128 |
| Batch hiệu dụng | 40 | 40 | 40 |
| Epoch | 10 | 10 | 10 |
| Optimizer | AdamW, lr 2e-5, eps 1e-8 | AdamW, lr 2e-5, wd 0.0 | AdamW, lr 2e-5, wd 0.0 |
| Scheduler | tuyến tính, warmup 0.06 | tuyến tính, warmup 0.06 | tuyến tính, warmup 0.06 |
| Độ chính xác | không nêu | fp16 | fp16 autocast |
| Chọn checkpoint | dev | Dev Macro-F1 (epoch 4) | Dev Macro-F1 |
| Seed | không công bố | 42 | 42, 123, 2024 |
| GPU | không nêu | Tesla T4 | T4 (Colab) |

**Lỗi tokenizer cần tránh.** Với Transformers 5.x, `AutoTokenizer.from_pretrained('uitnlp/visobert')` ép tệp BPE (`model_type=2`) sang bộ giải mã Unigram và để `model_max_length` không giới hạn vì thiếu `tokenizer_config.json`. `[TEAM]` dùng lớp bọc sentencepiece với bản đồ Fairseq (`<s>=0, <pad>=1, </s>=2, <unk>=3`, mảnh thường 4..15000, `<mask>=15001`). `[SOLO]` ghim Transformers 4.46.3 và dùng tokenizer chậm.

### 4.3. Dữ liệu ViHSD
Nguồn `sonlam1102/vihsd`. Ánh xạ nhãn: 0 CLEAN, 1 OFFENSIVE, 2 HATE.

| Split | Dòng | CLEAN | OFFENSIVE | HATE | Rỗng | Trùng trong split |
|---|---:|---:|---:|---:|---:|---:|
| train | 24,048 | 19,886 (82.69%) | 1,606 (6.68%) | 2,556 (10.63%) | 2 | 1,490 |
| dev | 2,672 | 2,190 (81.96%) | 212 (7.93%) | 270 (10.10%) | 0 | 22 |
| test | 6,680 | 5,548 (83.05%) | 444 (6.65%) | 688 (10.30%) | 0 | 104 |

Trùng chéo split (chuẩn hóa): train/dev 319, train/test 787, dev/test 92 câu. Giữ nguyên toàn bộ.
Con số trùng trong split của `[TEAM]` ViSoBERT (104 cho test) khác `[TEAM]` ViHateT5 (105) vì cách chuẩn hóa khác nhau; cần thống nhất khi công bố.

### 4.4. Kết quả `[TEAM]` (seed 42, epoch 4, test n = 6,680)

| Nguồn | Acc | Weighted-F1 | Macro-F1 |
|---|---:|---:|---:|
| `[PAPER]` Table 4 | 88.51 | 88.31 | 68.77 |
| `[TEAM]` | 88.52 | 88.01 | 67.66 |
| Chênh lệch | +0.01 | -0.30 | -1.11 |

Theo lớp (test): CLEAN F1 94.50, OFFENSIVE F1 45.13 (dev 57.30), HATE F1 63.36. Ma trận nhầm lẫn:

| Gold \ Pred | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,316 | 103 | 129 |
| OFFENSIVE | 177 | 176 | 91 |
| HATE | 210 | 57 | 421 |

Nguyên nhân chênh Macro-F1 -1.11 điểm:
1. Lớp OFFENSIVE chỉ chiếm 6.65% nhưng có trọng số 1/3 trong Macro-F1. Khoảng 15 đến 18 mẫu đổi quyết định đã đủ lệch ±1.1 điểm.
2. Paper không công bố seed và độ lệch chuẩn. Phương sai một seed khoảng ±0.5 đến 1.2 điểm. Bản tái lập độc lập của ViHateT5 cho ViSoBERT 67.71 (lệch -1.06), cho thấy biên độ này là đặc trưng của ViHSD.
3. `weight_decay = 0.0` gây quá khớp sớm: dev loss tăng từ 0.3284 (epoch 1) lên 0.5999 (epoch 4).
4. Khác framework, fp16 và tần suất đánh giá (cuối mỗi epoch).

Hiệu chuẩn: ECE 10-bin = 0.0948; 565/767 lỗi (73.7%) có độ tự tin từ 0.90 trở lên.
Lát cắt trùng lặp: 85 câu test trùng văn bản với train nhưng khác nhãn, mô hình đúng chỉ 12.94%; 712 câu trùng cùng nhãn đúng 100%. Tập chưa từng thấy (n = 5,883) đạt Macro-F1 67.67, gần bằng toàn tập.

### 4.5. Kết quả `[SOLO]`
Notebook: `repro/solo/visobert/ViSoBERT_ViHSD_solo.ipynb` (Colab, 3 seed). Kết quả thô: `repro/solo/visobert/results/`. Chọn epoch theo dev Macro-F1, chấm test một lần mỗi seed. Khoảng 873 s và đỉnh VRAM 3.75 GB mỗi seed.

| Seed | Epoch tốt nhất | Dev Macro-F1 | Test Macro-F1 | Test Acc | Test Weighted-F1 |
|---:|---:|---:|---:|---:|---:|
| 42 | 9 | 71.43 | 68.68 | 88.47 | 88.17 |
| 123 | 10 | 70.73 | 68.36 | 88.46 | 88.11 |
| 2024 | 3 | 71.90 | 67.84 | 87.98 | 87.85 |
| **Mean ± std** | | | **68.29 ± 0.42** | **88.30 ± 0.28** | **88.05 ± 0.17** |

So sánh: paper 68.77 / 88.51 / 88.31 (chênh -0.48 / -0.21 / -0.26); `[TEAM]` 67.66 (`[SOLO]` cao hơn 0.63).

Theo lớp (test, F1):

| Seed | CLEAN | OFFENSIVE | HATE |
|---:|---:|---:|---:|
| 42 | 94.43 | 47.91 | 63.68 |
| 123 | 94.39 | 46.04 | 64.66 |
| 2024 | 94.28 | 46.55 | 62.69 |

Ma trận nhầm lẫn seed 42 (hàng = thật; cột = CLEAN, OFFENSIVE, HATE):

| | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,289 | 124 | 135 |
| OFFENSIVE | 167 | 201 | 76 |
| HATE | 198 | 70 | 420 |

Nhận xét:
- **Tái lập tốt.** Paper (68.77) cách trung bình 0.48, tức khoảng 1.1 lần độ lệch chuẩn; seed 42 đạt 68.68, chỉ thấp hơn 0.09. Acc và Weighted-F1 lệch dưới 0.3 điểm.
- Phương sai giữa seed (± 0.42) lớn hơn nhiễu số học và giải thích được phần lớn chênh -1.11 của `[TEAM]` (67.66 nằm thấp hơn khoảng 1.5 độ lệch chuẩn).
- Khác `[TEAM]`: tokenizer (`XLMRobertaTokenizer`, Transformers 4.46.3) và vòng huấn luyện; ảnh hưởng riêng của từng yếu tố chưa tách được.
- Epoch tốt nhất rất khác nhau giữa seed (3, 9, 10) và dev Macro-F1 dao động quanh 70 đến 72 sau epoch 3, cho thấy không có điểm hội tụ rõ.
- Lớp OFFENSIVE vẫn yếu nhất (46 đến 48), giống mọi bản trước.

---

## 5. ViHateT5 trên ViHSD

### 5.1. Paper gốc
Nguyen, *ViHateT5: Enhancing Hate Speech Detection in Vietnamese With a Unified Text-to-Text Transformer Model*, Findings of ACL 2024. Checkpoint `tarudesu/ViHateT5-base-HSD` được fine-tune đa nhiệm trên ViHSD, ViCTSD và ViHOS. Macro-F1 ViHSD test công bố: 68.67. Các mô hình đơn nhiệm đối chứng trong paper: ViSoBERT 67.71, ViT5-base 66.95, mT5-base 66.76, PhoBERT_v2 66.60.

### 5.2. Hai phần thí nghiệm
Vì checkpoint công bố là đa nhiệm, so sánh công bằng cần tách:
- **Phần A.** Chạy lại checkpoint đa nhiệm trên test ViHSD để kiểm tra số công bố.
- **Phần B.** Fine-tune đơn nhiệm từ `tarudesu/ViHateT5-base` chỉ trên train của ViHSD, không trộn ViCTSD, ViHOS, không dùng nhãn AI của VOZ-HSD.

### 5.3. Thiết lập

| Hạng mục | `[PAPER]` | `[TEAM]` | `[SOLO]` (notebook Colab) |
|---|---|---|---|
| Đầu vào | tiền tố tác vụ | `"hate-speech-detection: " + free_text` | cùng tiền tố |
| Giải mã | không nêu | greedy, `max_new_tokens=16`, chuẩn hóa `.strip().upper()` | greedy, cùng chuẩn hóa |
| Learning rate | 3e-4 | 3e-4 | 3e-4 |
| Batch hiệu dụng | 32 | 16 × 2 | 16 × 2 |
| Epoch | 4 | 4 | 4 |
| Weight decay, warmup | không nêu | 0.01, 0.1 | 0.01, 0.1 |
| Độ dài nguồn tối đa | 256 | 256 | 256 |
| Độ chính xác | FP32 (A6000, batch 32) | BF16 (Colab), kiểm lại RTX 3050 | autocast bf16 nếu GPU hỗ trợ, ngược lại fp32 |
| Seed | không nêu | 42 | 42 |
| Chọn checkpoint | không nêu | Dev Macro-F1 (epoch 2) | Dev Macro-F1 |

Ghi chú: checkpoint trên Hugging Face chỉ có trọng số Flax (`flax_model.msgpack`), phải chuyển sang PyTorch (`from_flax=True`) trước khi fine-tune.

### 5.4. Kết quả `[TEAM]` (test, n = 6,680)

| Thiết lập | Phần cứng, dtype | Val MF1 | Test MF1 | Chênh với paper |
|---|---|---:|---:|---:|
| Paper, đa nhiệm | A6000, FP32, batch 32 | không nêu | 68.67 | 0.00 |
| Chạy lại checkpoint đa nhiệm | RTX 3050, FP32, batch 32 | 71.16 | 68.67 | 0.00 |
| Chạy lại checkpoint đa nhiệm | Colab, BF16, batch 64 | 70.93 | 68.84 | +0.17 |
| Fine-tune đơn nhiệm, epoch 2 | Colab, BF16, 16 × 2 | 70.70 | 67.98 | -0.69 |
| Kiểm lại checkpoint đơn nhiệm | RTX 3050, BF16, batch 32 | 70.74 | 67.93 | -0.74 |

Số học và batch làm lệch khoảng 0.05 đến 0.17 điểm: cùng checkpoint đa nhiệm khác nhau 10/6,680 mẫu giữa FP32 và BF16; checkpoint đơn nhiệm khác 3/6,680 mẫu giữa hai máy.

Theo lớp (test):

| Lớp | Đa nhiệm P/R/F1 | Đơn nhiệm P/R/F1 | Chênh F1 |
|---|---|---|---:|
| CLEAN | 93.71 / 95.80 / 94.74 | 92.66 / 95.73 / 94.17 | -0.57 |
| OFFENSIVE | 53.70 / 44.14 / 48.45 | 54.40 / 45.95 / 49.82 | +1.37 |
| HATE | 65.01 / 60.76 / 62.81 | 65.97 / 54.94 / 59.95 | -2.86 |

Nguyên nhân chính của lệch -0.69: toàn bộ phần lệch âm nằm ở lớp HATE (Recall giảm từ 60.76 xuống 54.94). Bản đa nhiệm học thêm ViCTSD và ViHOS nên nhận diện tốt hơn câu thù ghét không dùng từ chửi trực tiếp. Bản đơn nhiệm nghiêng về CLEAN ở ca ranh giới: 250 câu HATE bị đoán thành CLEAN, so với 196 ở bản đa nhiệm. Hai mô hình dự đoán giống nhau 93.23% mẫu.

Hội tụ sớm: dev Macro-F1 cao nhất ở epoch 2 (70.70) rồi giảm (69.62, 69.27) trong khi train loss tiếp tục giảm (0.1414 xuống 0.0430).

Hiệu năng phần cứng (RTX 3050 6 GB): inference đa nhiệm FP32 đỉnh 1,338.51 MB, 55.51 s cho 6,680 mẫu; fine-tune cục bộ batch 4 × 8 đỉnh 2,705.61 MB nhưng khoảng 26 phút mỗi epoch, nên fine-tune 4 epoch chạy trên Colab (khoảng 16.9 phút).

Khuyến nghị cho so sánh sau này: dùng mốc đơn nhiệm 67.98 để so ngang điều kiện với PhoBERT và ViSoBERT, ghi riêng mốc đa nhiệm 68.67 kèm chú thích có dùng ViCTSD và ViHOS.

### 5.5. Kết quả `[SOLO]`
Notebook: `repro/solo/vihate5/ViHateT5_ViHSD_solo.ipynb`. Kết quả thô: `repro/solo/vihate5/results/`. Chạy trên Colab, seed 42, 0 đầu ra không hợp lệ. Đỉnh VRAM huấn luyện 7,507.82 MB và 2,391.5 s cho 4 epoch, phù hợp chế độ fp32 (GPU không dùng bf16). Số học fp32 khác bản `[TEAM]` (BF16).

| Thiết lập | Test Macro-F1 | Test Acc | Weighted-F1 | Chênh với paper / bản `[TEAM]` |
|---|---:|---:|---:|---|
| A. Checkpoint đa nhiệm công bố | 68.96 | 88.83 | 88.46 | +0.29 so với paper 68.67; +0.29 so với `[TEAM]` FP32 68.67 |
| B. Đơn nhiệm, seed 42, epoch 3 | 66.30 | 87.77 | 87.14 | -1.68 so với `[TEAM]` đơn nhiệm 67.98 |

Theo lớp (test):

| Lớp | A. đa nhiệm P/R/F1 | B. đơn nhiệm P/R/F1 |
|---|---|---|
| CLEAN | 93.71 / 95.84 / 94.76 | 92.30 / 95.89 / 94.06 |
| OFFENSIVE | 53.76 / 45.05 / 49.02 | 50.98 / 46.85 / 48.83 |
| HATE | 65.77 / 60.61 / 63.09 | 65.94 / 48.69 / 56.02 |

Ma trận nhầm lẫn (hàng = thật, cột = dự đoán: CLEAN, OFFENSIVE, HATE):

| A. đa nhiệm | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,317 | 97 | 134 |
| OFFENSIVE | 161 | 200 | 83 |
| HATE | 196 | 75 | 417 |

| B. đơn nhiệm | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,320 | 110 | 118 |
| OFFENSIVE | 181 | 208 | 55 |
| HATE | 263 | 90 | 335 |

Tiến trình huấn luyện đơn nhiệm (dev):

| Epoch | Train loss | Dev Macro-F1 | Dev Acc |
|---:|---:|---:|---:|
| 1 | 0.7449 | 60.26 | 86.26 |
| 2 | 0.1624 | 56.96 | 86.19 |
| 3 | 0.1267 | **68.37** | 87.54 |
| 4 | 0.0834 | 67.84 | 87.13 |

Nhận xét (seed 42):
- Phần A tái lập tốt: 68.96 so với 68.67 của paper (+0.29), hơi lớn hơn chênh FP32/BF16 đã thấy ở `[TEAM]` (0.05 đến 0.17). Cấu trúc lỗi giống `[TEAM]`: HATE → CLEAN 196 câu.

**Đơn nhiệm, 3 seed** (seed 123, 2024 chạy trên Kaggle T4, cùng mã; seed 42 trên Colab):

| Seed | Epoch tốt nhất | Dev Macro-F1 cao nhất | Test Macro-F1 | Test Acc | HATE Recall / F1 |
|---:|---:|---:|---:|---:|---|
| 42 | 3 | 68.37 | 66.30 | 87.77 | 48.69 / 56.02 |
| 123 | 4 | 70.01 | 66.68 | 87.62 | 56.83 / 59.47 |
| 2024 | 4 | 69.59 | 66.61 | 87.49 | 58.28 / 59.85 |
| Mean ± std | | | **66.53 ± 0.20** | 87.63 | |

- Ba seed rất gần nhau (độ lệch chuẩn 0.20). Vì vậy việc thấp hơn `[TEAM]` 67.98 khoảng 1.45 điểm **không phải do seed xui**, mà do khác biệt có hệ thống giữa hai cách chạy.
- Nghi ngờ (chưa kiểm chứng bằng ablation): vòng huấn luyện tự viết (thứ tự batch, bỏ batch cuối), fp32 so với BF16, chuẩn loss khi tích lũy gradient. Cần xác nhận bằng cách chạy mã `[TEAM]` trên cùng GPU.
- Đơn nhiệm vẫn thấp hơn đa nhiệm (66.53 so với 68.96 của chính bản `[SOLO]`), cùng chiều với `[TEAM]` và với kết luận rằng ViCTSD và ViHOS giúp lớp HATE.
- Dev đôi khi dao động mạnh giữa epoch (seed 42: 60.26, 56.96, 68.37, 67.84), nên chọn checkpoint theo dev là bắt buộc.

---

## 6. So sánh chéo và nhận xét về khả năng tái lập

| Paper | Mốc paper | `[TEAM]` | Chênh | Mức tái lập |
|---|---:|---:|---:|---|
| ViSoBERT, ViHSD Macro-F1 | 68.77 | 67.66; `[SOLO]` 68.29 ± 0.42 | -1.11; -0.48 | Tái lập tốt |
| ViHateT5 đa nhiệm, ViHSD Macro-F1 | 68.67 | 68.67 / 68.84 | 0.00 / +0.17 | Khớp |
| ViHateT5 đơn nhiệm, ViHSD Macro-F1 | không có | 67.98 | `[SOLO]` 66.53 ± 0.20 | Lệch hệ thống -1.45 giữa hai cách chạy |
| ViHateT5 đa nhiệm chạy lại (`[SOLO]`) | 68.67 | 68.67 / 68.84 | `[SOLO]` 68.96 (+0.29) | Khớp |
| ViHOS, Single/Multi F1 | 0.70 đến 0.73 | 0.70 đến 0.74 | trong ±0.03 | Khớp ở mức hợp lý |
| ViHOS, All F1 | 0.7467 đến 0.7770 | 0.7647 đến 0.8282 | | Không so sánh trực tiếp (mục 3.6) |

Nhận xét:
- Trên ViHSD, mọi mô hình tốt đều quanh 67 đến 69 Macro-F1. Chênh lệch giữa chúng nhỏ hơn hoặc bằng độ lệch do một seed hoặc do FP32 so với BF16 (0.05 đến 0.17 điểm). Muốn kết luận hơn kém giữa mô hình cần nhiều seed và kiểm định.
- Điểm yếu chung: lớp OFFENSIVE (F1 khoảng 45 đến 50) và HATE bị đoán thành CLEAN (210 đến 250 câu). Đây là hướng cho phân tích lỗi và kiểm tra độ bền sau này.
- Nhiễu nhãn: 85 câu test trùng với train nhưng khác nhãn, mô hình đúng 12.94%.

## 7. Hạn chế
- `[TEAM]` chạy 1 seed, không có khoảng tin cậy.
- ViHateT5 đa nhiệm `[SOLO]` chỉ chạy 1 seed.
- PhoBERT large `[SOLO]` thấp hơn paper 0.021 đến 0.023 ở Single/Multi, nguyên nhân chưa xác định.
- Chưa xác nhận cách paper ViHOS tính F1 cho bình luận sạch.
- BiLSTM-CRF không có PhoW2V và cho số cao hơn paper nhiều, chưa giải thích được; không coi là tái lập.
- XLM-R base `[SOLO]` thấp hơn paper 0.015 đến 0.024 ở Single/Multi.
- ViHateT5 đơn nhiệm `[SOLO]` thấp hơn `[TEAM]` 1.45, nguyên nhân chưa xác định.

## 8. Cách chạy lại

ViHOS trên Kaggle (dataset private `nguyentoan25/vihos-repro-data`):
```powershell
python -m kaggle kernels push -p <thư mục kernel> --accelerator NvidiaTeslaT4
```
Cần secret `HF_TOKEN` (loại Read, tài khoản đã được cấp quyền `vinai/phobert-*`) cho kernel PhoBERT.

ViSoBERT và ViHateT5: mở notebook trong `repro/solo/visobert/` và `repro/solo/vihate5/` trên Colab, chọn GPU, chạy từ trên xuống. Dữ liệu ViHSD tự tải từ `github.com/sonlam1102/vihsd`.

## 9. Tài liệu tham khảo
- Hoang, P. G., Luu, C. D., Tran, K. Q., Nguyen, K. V., Nguyen, N. L.-T. (2023). ViHOS: Hate Speech Spans Detection for Vietnamese. EACL 2023.
- Nguyen, Q.-N., Phan, T. C., Nguyen, D.-V., Nguyen, K. V. (2023). ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing. EMNLP 2023, tr. 5191 đến 5207.
- Nguyen, L. T. (2024). ViHateT5: Enhancing Hate Speech Detection in Vietnamese With a Unified Text-to-Text Transformer Model. Findings of ACL 2024.
- Luu, S. T., Nguyen, K. V., Nguyen, N. L.-T. (2021). A Large-Scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts. IEA/AIE 2021.
- Pavlopoulos, J. et al. (2021). SemEval-2021 Task 5: Toxic Spans Detection.


---

## 10. Xây dựng mô hình

### 10.1. Hai họ bài toán

| | ViHOS | ViSoBERT, ViHateT5 (ViHSD) |
|---|---|---|
| Kiểu bài toán | Gán nhãn chuỗi (mỗi token một nhãn `O`, `B-T`, `I-T`) | Phân loại cả bình luận 3 lớp: CLEAN, OFFENSIVE, HATE |
| Đầu ra dùng để chấm | Tập chỉ số ký tự thuộc span | Một nhãn mỗi bình luận |
| Metric chính | F1 mức ký tự trung bình theo bình luận | Macro-F1 |

### 10.2. ViHOS: ba họ mô hình

**Quy trình dữ liệu chung (mọi mô hình).**
1. Đọc cặp tệp: BIO (`Word`, `Tag`, `sentence_id`) và văn bản gốc (`content`, `index_spans`). Gom token theo `sentence_id` (8,844 / 1,106 / 1,106 câu, khớp số dòng của tệp gốc).
2. Mô hình mức từ (PhoBERT) dùng tệp `*_BIO_Word.csv` (đã tách từ bằng VnCoreNLP, từ ghép nối bằng `_`). Mô hình mức âm tiết (XLM-R, BiLSTM-CRF) dùng tệp `*_BIO_syllable.csv`.
3. Đọc CSV với `keep_default_na=False` để không biến chuỗi như `NA`, `null` thành giá trị thiếu.

**Mô hình Transformer (PhoBERT, XLM-R).**
- Backbone tiền huấn luyện + một lớp tuyến tính 3 đầu ra trên biểu diễn từng token (`AutoModelForTokenClassification`).
- Chuỗi con: mỗi từ/âm tiết được tách thành các mảnh subword bằng tokenizer của mô hình. Nhãn thật chỉ gán cho **mảnh đầu**; các mảnh sau bị bỏ qua khi tính loss (`-100`). Khi suy luận, nhãn của từ lấy từ mảnh đầu. Đây là quy ước phổ biến; paper không mô tả chi tiết quy tắc subword, nên đây là lựa chọn của bản tái lập.
- Độ dài tối đa 256 mảnh. Bình luận dài nhất ở mức âm tiết có 172 token, nên không bị cắt trong thực tế; token vượt giới hạn (nếu có) mặc định dự đoán `O`.
- Loss: cross-entropy trên các vị trí không bị bỏ.

| Mô hình | Checkpoint | Mức | Tham số |
|---|---|---|---:|
| PhoBERT base | `vinai/phobert-base` (paper, `[SOLO]`); `vinai/phobert-base-v2` (`[TEAM]`) | Từ | 134,409,987 (bản v2) |
| PhoBERT large | `vinai/phobert-large` | Từ | 368,116,739 |
| XLM-R base | `xlm-roberta-base` | Âm tiết | 277,455,363 |
| XLM-R large | `xlm-roberta-large` | Âm tiết | 558,843,907 |

**BiLSTM-CRF.**
- Embedding (100 chiều) → dropout → BiLSTM → dropout → lớp tuyến tính ra 3 nhãn → CRF.
- `[PAPER]`: embedding PhoW2V đóng băng ban đầu, hidden 60, dropout 0.1/0.1, Adam lr 1e-3, batch 64, 10 epoch.
- `[TEAM]`: hidden 256, 2 lớp, dropout 0.3, 30 epoch, 1,780,170 tham số, embedding ngẫu nhiên (không tải được PhoW2V).
- `[SOLO]`: đúng thông số paper (hidden 60, dropout 0.1/0.1, 10 epoch) nhưng embedding ngẫu nhiên vì không có PhoW2V. Mã có đường dẫn nạp PhoW2V nếu bạn thêm tệp `*100*.txt` vào dataset Kaggle; ghi số lần khớp từ vựng (`phow2v_hits`) vào kết quả.
- CRF học ma trận chuyển tiếp mềm, không cấm cứng chuyển `O` → `I-T`; vì vậy vẫn có dự đoán không hợp lệ (42 câu trên test với bản `[TEAM]`).

**Vòng huấn luyện Transformer (bản `[SOLO]`).**
- AdamW lr 2e-5, weight decay 0, warmup 6% rồi giảm tuyến tính, clip gradient 1.0, batch 8, 10 epoch.
- Trộn ngẫu nhiên mỗi epoch bằng bộ sinh số có seed; padding động theo batch.
- Độ chính xác hỗn hợp fp16 (`autocast` + `GradScaler`) trên T4.
- Mỗi epoch đánh giá dev (All Char-F1); lưu bản sao trọng số tốt nhất. Cuối cùng chấm test hai lần: mô hình epoch cuối và mô hình tốt nhất theo dev. Test không tham gia chọn mô hình.

**Suy luận và đổi nhãn về ký tự.**
1. Dự đoán nhãn từng token.
2. Mọi token có nhãn khác `O` được coi là thuộc span (phân biệt `B`/`I` không ảnh hưởng điểm ký tự).
3. Tìm từng token trong văn bản gốc theo thứ tự (con trỏ chạy tiến). Từ ghép mức từ đổi `_` thành khoảng trắng.
4. Tập ký tự của token: các ký tự không phải khoảng trắng, bỏ dấu câu `. , ! ? ; :` ở hai đầu token. Nếu token này là `I-T` và token trước thuộc span, thêm khoảng trắng nằm giữa.
5. So tập ký tự dự đoán và tập vàng `index_spans`.

Kiểm tra tính đúng: đổi **nhãn vàng** qua chính quy trình này cho F1 = 0.9959 (âm tiết), 0.9875 (từ) trên test. Đây là trần của phép ánh xạ, không phải của mô hình.

**Metric.** Với mỗi bình luận: P = |dự đoán ∩ vàng| / |dự đoán|, R = |dự đoán ∩ vàng| / |vàng|, F1 điều hòa. Cả hai tập rỗng: F1 = 1. Chỉ một tập rỗng: 0. Trung bình theo bình luận cho các nhóm: Clean, Single (đúng 1 span), Multi (từ 2 span), Span-only (Single + Multi), All.

### 10.3. ViSoBERT (phân loại ViHSD)

- **Kiến trúc.** ViSoBERT dùng kiến trúc XLM-R, tiền huấn luyện trên văn bản mạng xã hội tiếng Việt (khoảng 1 GB), từ vựng BPE 15,000 (15,002 mục theo ánh xạ Fairseq), 97,568,259 tham số.
- **Đầu phân loại.** `XLMRobertaForSequenceClassification`: biểu diễn token `<s>`, qua dropout, lớp tuyến tính 768 → 768, hàm kích hoạt, dropout, lớp tuyến tính 768 → 3.
- **Đầu vào.** Văn bản thô, không tách từ, giữ emoji và teencode. Cắt ở 128 token (chỉ 0.07% mẫu train bị cắt).
- **Huấn luyện.** Cross-entropy, AdamW lr 2e-5, batch 40, 10 epoch, warmup 6%, clip 1.0, fp16. Đánh giá dev cuối mỗi epoch; chọn epoch có Macro-F1 dev cao nhất.
- **Rủi ro tokenizer.** Xem mục 4.2: tokenizer phải giữ nguyên BPE và ánh xạ ID kiểu Fairseq, nếu không điểm giảm âm thầm.
- **Hai dòng rỗng** trong train được giữ (`<s></s>`) để giữ đủ 24,048 mẫu.

### 10.4. ViHateT5 (phân loại bằng sinh văn bản)

- **Kiến trúc.** T5 (bản base) kiểu mã hóa-giải mã. Phân loại được phát biểu thành sinh văn bản: đầu vào `hate-speech-detection: <bình luận>`, đầu ra là chuỗi `CLEAN`, `OFFENSIVE` hoặc `HATE`.
- **Checkpoint.** `tarudesu/ViHateT5-base` (tiền huấn luyện, chỉ có trọng số Flax, phải chuyển sang PyTorch) và `tarudesu/ViHateT5-base-HSD` (đã fine-tune đa nhiệm trên ViHSD, ViCTSD, ViHOS).
- **Huấn luyện đơn nhiệm.** Teacher forcing với nhãn dạng chữ; loss cross-entropy trên token đầu ra (padding đặt `-100`). AdamW lr 3e-4, weight decay 0.01, warmup 10% rồi giảm tuyến tính, batch hiệu dụng 32 (16 × 2 tích lũy gradient), 4 epoch, độ dài nguồn tối đa 256, clip gradient 1.0.
- **Suy luận.** Giải mã tham lam (`num_beams=1`, `do_sample=False`, `max_new_tokens=16`). Chuẩn hóa `.strip().upper()` rồi so với ba nhãn. Đầu ra không khớp được đếm là không hợp lệ (bản `[TEAM]`: 0 trên 6,680 mẫu).
- **Độ chính xác số học.** T5 dễ mất ổn định ở fp16. Bản `[TEAM]` dùng bf16; notebook `[SOLO]` dùng autocast bf16 khi GPU hỗ trợ (giữ trọng số fp32), ngược lại chạy fp32.
- **Khác biệt với bộ phân loại.** Không có đầu phân loại riêng nên không có xác suất lớp mặc định; việc hiệu chuẩn xác suất như ViSoBERT cần thêm bước (ví dụ lấy log-xác suất của ba chuỗi nhãn). Chưa làm.

### 10.5. Tóm tắt khác biệt kỹ thuật

| Hạng mục | ViHOS | ViSoBERT | ViHateT5 |
|---|---|---|---|
| Biểu diễn đầu ra | 3 nhãn trên mỗi token | 3 logit cho cả câu | chuỗi nhãn chữ |
| Loss | CE theo token (CRF cho BiLSTM) | CE theo câu | CE theo token đầu ra |
| Tiền xử lý | Tách từ cho PhoBERT; âm tiết cho XLM-R | Văn bản thô | Tiền tố tác vụ |
| Rủi ro chính | Ánh xạ token → ký tự; tính F1 câu sạch | Tokenizer; lớp OFFENSIVE hiếm | Chuyển Flax → PyTorch; ổn định số học |
| Kích thước | 1.8M đến 278M (base) | 97.6M | cỡ T5-base |

---

## 11. Đánh giá chất lượng

Mọi số bên dưới là `[TEAM]` (seed 42, test) trừ khi ghi khác. Phần `[SOLO]` được thêm vào khi chạy xong.

### 11.1. ViHOS: chất lượng theo nhóm bình luận và theo token

**Theo nhóm bình luận (test, n = 1,106).**

| Nhóm | Số lượng | PhoBERT-v2 F1 | XLM-R base F1 | BiLSTM-CRF F1 |
|---|---:|---:|---:|---:|
| Clean | 575 | 0.9252 | 0.9078 | 0.9113 |
| Single-span | 235 | 0.7066 | 0.7003 | 0.5627 |
| Multi-span | 296 | 0.7362 | 0.7144 | 0.6401 |
| Span-only | 531 | 0.7231 | 0.7082 | 0.6059 |
| All | 1,106 | 0.8282 | 0.8120 | 0.7647 |

Nhận xét:
- Khoảng cách Transformer so với BiLSTM-CRF tập trung ở bình luận **có span** (Span-only 0.72 so với 0.61); ở bình luận sạch ba mô hình gần nhau (0.91 đến 0.93).
- Multi-span cao hơn Single-span ở cả ba mô hình, cùng chiều với paper. Paper giải thích bằng việc bình luận nhiều span có nhiều bằng chứng để học.
- Với PhoBERT, F1 test cao hơn dev (0.8282 so với 0.8147). Chênh lệch này nhỏ so với phương sai giữa seed; chưa kết luận được khi chỉ có 1 seed.

**Theo token BIO (test).**

| Mô hình | Accuracy | Macro-F1 | F1 `O` | F1 `B-T` | F1 `I-T` |
|---|---:|---:|---:|---:|---:|
| PhoBERT-v2 (từ) | 90.12% | 74.74% | 95.05% | 71.30% | 57.87% |
| XLM-R base (âm tiết) | 88.57% | 73.15% | 94.06% | 68.96% | 56.41% |
| BiLSTM-CRF (âm tiết) | 86.85% | 66.02% | 93.42% | 61.51% | 43.12% |

Nhãn `I-T` luôn yếu nhất (F1 43 đến 58): mô hình tìm được điểm bắt đầu span (`B-T`) tốt hơn việc kéo dài hết span. Đây khớp với nhóm lỗi "ranh giới span" mà paper nêu.

**Ma trận nhầm lẫn token (test; hàng = thật, cột = dự đoán).**

PhoBERT-v2:

| | O | B-T | I-T |
|---|---:|---:|---:|
| O | 10,644 | 236 | 243 |
| B-T | 257 | 882 | 125 |
| I-T | 373 | 92 | 572 |

XLM-R base:

| | O | B-T | I-T |
|---|---:|---:|---:|
| O | 10,783 | 275 | 321 |
| B-T | 279 | 871 | 115 |
| I-T | 486 | 115 | 671 |

Lỗi lớn nhất của cả hai: `I-T` bị đoán thành `O` (373 và 486), tức mô hình dừng span sớm.

**Chuyển tiếp BIO không hợp lệ** (`O` → `I-T` hoặc bắt đầu bằng `I-T`, test): PhoBERT 73, XLM-R 56, BiLSTM-CRF 42. Không mô hình nào bị cấm cứng; có thể thêm bước hậu xử lý nếu cần.

**Hội tụ và quá khớp (dev, `[TEAM]`).**
- PhoBERT: All F1 dev đạt 0.8147 ở epoch 5; train loss giảm đều (0.499 xuống 0.070) trong khi dev loss tăng từ epoch 2 (0.3084 lên 0.4573 ở epoch 8) → quá khớp rõ sau epoch 2 đến 5.
- XLM-R: All F1 dev tăng đến epoch 10 (0.8092) dù dev loss tăng từ epoch 2; F1 và loss tách nhau, nên cần theo F1 chứ không theo loss.
- BiLSTM-CRF: tốt nhất ở epoch 3 (0.7757), dừng sớm ở epoch 8.
- Chi phí (T4): PhoBERT 517.5 s (8 epoch), XLM-R 2,041.7 s (10 epoch), BiLSTM-CRF 123.0 s (8 epoch).

**Phân tích lỗi theo paper** (100 mẫu dev, PhoBERT Large và XLM-R Large): lỗi dự đoán sai span, sai ranh giới, ám chỉ, lỗi gán nhãn, thiếu ngữ cảnh. Ví dụ paper: mô hình mức từ khó với từ có dấu sao (`b**i`), XLM-R mức âm tiết xử lý tốt hơn. Ví dụ ẩn dụ chính trị ("đám cờ vàng") cả hai mô hình đều bỏ sót.

### 11.2. ViSoBERT: chất lượng trên ViHSD

**Theo lớp (checkpoint epoch 4, seed 42).**

| Lớp | Dev F1 | Test P | Test R | Test F1 | Chênh dev → test |
|---|---:|---:|---:|---:|---:|
| CLEAN | 94.57 | 93.21 | 95.82 | 94.50 | -0.07 |
| OFFENSIVE | 57.30 | 52.38 | 39.64 | 45.13 | -12.17 |
| HATE | 62.59 | 65.68 | 61.19 | 63.36 | +0.77 |
| Macro | 71.49 | | | 67.66 | -3.83 |

**Cặp lỗi lớn nhất** (767 lỗi / 6,680 = 11.48%): HATE → CLEAN 210 (27.4% lỗi), OFFENSIVE → CLEAN 177 (23.1%). Hai cặp chiếm 50.5% tổng lỗi. Đây là rủi ro bỏ lọt nội dung độc hại.

**Hội tụ (dev, 10 epoch).** Dev Macro-F1: 65.14, 70.19, 70.67, 71.49 (epoch 4), rồi dao động 70.45 đến 71.18. Dev loss thấp nhất ở epoch 1 (0.3284), tăng gấp 1.83 lần ở epoch 4 và 2.43 lần ở epoch 10 → quá khớp do không dùng weight decay. Thời gian khoảng 87 s mỗi epoch, 904.73 s cho 10 epoch, đỉnh VRAM 3,358.78 MB.

**Hiệu chuẩn.** ECE 10-bin = 0.0948. Độ tự tin trung bình trên mẫu đúng 0.9884, trên mẫu sai 0.9139; 565/767 lỗi có độ tự tin từ 0.90. Mô hình sai nhưng rất chắc chắn, nên không thể dùng xác suất thô làm tín hiệu "cần người duyệt".

**Theo lát cắt dữ liệu (test).**

| Lát cắt | n | Acc | Macro-F1 |
|---|---:|---:|---:|
| Toàn bộ | 6,680 | 88.52 | 67.66 |
| Chưa từng thấy trong train | 5,883 | 88.22 | 67.67 |
| Trùng train, cùng nhãn | 712 | 100.00 | 100.00 |
| Trùng train, khác nhãn | 85 | 12.94 | 10.30 |
| ≤ 5 từ | 2,071 | 93.43 | 74.22 |
| 6 đến 15 từ | 3,290 | 88.36 | 64.20 |
| 16 đến 40 từ | 1,105 | 81.54 | 60.98 |
| > 40 từ | 214 | 79.44 | 61.51 |

Hai điều đáng chú ý: (1) mô hình học thuộc câu trùng nhưng sai 87% trên câu bị gán nhãn khác, tức nhiễu nhãn gốc của ViHSD; (2) Macro-F1 giảm 13.24 điểm từ câu ngắn (≤ 5 từ) xuống câu dài (16 đến 40 từ).

### 11.3. ViHateT5: chất lượng trên ViHSD

**Theo lớp (test) và ma trận nhầm lẫn.**

| Lớp | Đa nhiệm (FP32) P/R/F1 | Đơn nhiệm (BF16) P/R/F1 |
|---|---|---|
| CLEAN | 93.71 / 95.80 / 94.74 | 92.66 / 95.73 / 94.17 |
| OFFENSIVE | 53.70 / 44.14 / 48.45 | 54.40 / 45.95 / 49.82 |
| HATE | 65.01 / 60.76 / 62.81 | 65.97 / 54.94 / 59.95 |
| Macro-F1 / Acc | 68.67 / 88.76 | 67.98 / 88.22 |

Đa nhiệm:

| | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,315 | 95 | 138 |
| OFFENSIVE | 161 | 196 | 87 |
| HATE | 196 | 74 | 418 |

Đơn nhiệm:

| | CLEAN | OFFENSIVE | HATE |
|---|---:|---:|---:|
| CLEAN | 5,311 | 111 | 126 |
| OFFENSIVE | 171 | 204 | 69 |
| HATE | 250 | 60 | 378 |

**So sánh từng mẫu.** Hai mô hình đoán giống nhau trên 6,228 mẫu (93.23%), khác nhau trên 452 mẫu: bản đa nhiệm đúng 211, bản đơn nhiệm đúng 175, cả hai cùng sai (khác nhãn) 66. Trên các mẫu HATE mà hai bản khác nhau, bản đa nhiệm đúng 94 mẫu mà bản đơn nhiệm sai (75 mẫu bị đẩy về CLEAN, 19 về OFFENSIVE); bản đơn nhiệm đúng 54.

**Hội tụ đơn nhiệm (dev).**

| Epoch | Train loss | Dev Macro-F1 | Dev Acc |
|---:|---:|---:|---:|
| 1 | 1.0312 | 66.03 | 87.09 |
| 2 | 0.1414 | **70.70** | 88.40 |
| 3 | 0.0820 | 69.62 | 88.29 |
| 4 | 0.0430 | 69.27 | 87.87 |

Hội tụ rất sớm; epoch 2 tốt nhất, sau đó train loss vẫn giảm nhưng dev giảm 1.08 điểm. Chọn theo dev tránh được suy giảm này.

**Độ ổn định số học.** Cùng checkpoint đa nhiệm khác nhau 10/6,680 mẫu giữa FP32 (RTX 3050, batch 32, 68.67) và BF16 (Colab, batch 64, 68.84); checkpoint đơn nhiệm khác 3/6,680 mẫu giữa Colab và RTX 3050 (67.98 so với 67.93). Mọi chênh lệch dưới 0.2 điểm Macro-F1 trong nhóm này nên coi là nhiễu số học, không phải khác biệt mô hình.

**Tài nguyên (RTX 3050 6 GB).** Suy luận đa nhiệm FP32: đỉnh 1,338.51 MB, 55.51 s cho 6,680 mẫu. Suy luận đơn nhiệm BF16: 810.99 MB, 34.02 s. Fine-tune đơn nhiệm trên Colab: đỉnh 4,984.87 MB, khoảng 243 s mỗi epoch (1,015.27 s tổng cho 4 epoch).

### 11.4. So sánh chất lượng giữa ba paper trên cùng mặt phẳng ViHSD

| Mô hình (test ViHSD, Macro-F1) | Số |
|---|---:|
| ViHateT5-base-HSD, đa nhiệm (paper = chạy lại) | 68.67 |
| ViSoBERT (paper, EMNLP 2023) | 68.77 |
| ViHateT5 đơn nhiệm (`[TEAM]`) | 67.98 |
| ViSoBERT tái lập (`[TEAM]`) | 67.66 |
| ViSoBERT tái lập bởi paper ViHateT5 | 67.71 |

Mọi mô hình nằm trong khoảng 1.2 điểm. Với một seed và độ lệch FP32/BF16 cỡ 0.1 đến 0.2 điểm, độ lệch seed cỡ 0.5 đến 1.2 điểm, chưa đủ cơ sở xếp hạng ViSoBERT và ViHateT5. Muốn xếp hạng cần ít nhất 3 seed cho cả hai và kiểm định (bootstrap trên tập test).

### 11.5. Điểm yếu chung và hàm ý

1. **Lớp thiểu số OFFENSIVE** (6.65% test): F1 khoảng 45 đến 50 ở mọi mô hình; ảnh hưởng lớn nhất lên Macro-F1.
2. **HATE bị đoán thành CLEAN**: 196 đến 250 câu, nguy cơ bỏ lọt lớn nhất.
3. **Câu dài** giảm Macro-F1 mạnh (ViSoBERT: 74.22 xuống 60.98). Với ViHOS, bình luận có span khó hơn bình luận sạch (Span-only 0.72 so với Clean 0.93) và `I-T` yếu hơn `B-T`.
4. **Nhiễu nhãn và trùng lặp**: 85 câu test trùng train khác nhãn; chặn trần chất lượng đạt được.
5. **Quá khớp sớm** ở cả ba (best epoch 2 đến 5), nên chọn checkpoint theo dev là bắt buộc, và nên thử weight decay/early stopping.

### 11.6. Chất lượng bản tự chạy `[SOLO]`
- **ViHOS** (mục 3.7): Single/Multi khớp paper cho XLM-R large và PhoBERT base, còn PhoBERT large thấp hơn khoảng 0.02; độ lệch chuẩn giữa 3 seed nhỏ (All F1 ≤ 0.003 với mô hình Transformer), nên chênh giữa XLM-R large và base (khoảng 0.016 All F1) đáng tin hơn so với chênh một seed. Span-only XLM-R large 0.728 cao nhất. BiLSTM-CRF mức từ biến động mạnh nhất (Clean ± 0.036).
- **ViHateT5** (mục 5.5): đơn nhiệm ổn định giữa các seed (± 0.20) nhưng thấp hơn `[TEAM]`; HATE Recall dao động 48.69 đến 58.28 dù Macro-F1 gần như không đổi, tức các seed đánh đổi giữa các lớp.
- **ViSoBERT** (mục 4.5): 68.29 ± 0.42, cách paper 0.48; OFFENSIVE F1 46 đến 48 là lớp yếu nhất.
- Bản `[SOLO]` không lưu ma trận nhầm lẫn BIO; muốn có thì tính lại từ tệp `*_test_preds.json` (chỉ có tập ký tự dự đoán, không có nhãn token).
