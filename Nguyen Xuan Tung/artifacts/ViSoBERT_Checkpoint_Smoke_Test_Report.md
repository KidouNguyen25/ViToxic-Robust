# Kiểm Tra Checkpoint Công Khai và Chạy Inference Smoke Test — ViSoBERT (`uitnlp/visobert`)

> [!IMPORTANT]
> **Phạm vi nghiệm thu:** Đây là báo cáo **kiểm tra checkpoint và chạy thử nghiệm suy luận (inference-only smoke test)** trên batch nhỏ bằng phần cứng CPU cục bộ (`no_grad`, không cập nhật trọng số). Báo cáo **không** phải tái lập huấn luyện tiền huấn luyện (*pre-training reproduction*) hay tinh chỉnh tác vụ xuôi (*fine-tuning reproduction*); sự khác biệt giữa ba mức độ này được trình bày tường minh tại Mục 5.

---

## 1. Bảng Thông Tin Checkpoint, Tokenizer và Kho Lưu Trữ

Toàn bộ định danh và mã băm (SHA) dưới đây được truy vấn trực tiếp từ Hugging Face Hub API (`/api/models/uitnlp/visobert`, `/tree/main`) và `git` cục bộ của kho mã nguồn chính thức.

| Hạng mục | Giá trị xác minh | Ghi chú kiểm chứng |
| :--- | :--- | :--- |
| **Hugging Face Model ID** | `uitnlp/visobert` | URL: https://huggingface.co/uitnlp/visobert |
| **Quyền truy cập checkpoint** | Công khai (`private: false`, `gated: false`) | Tải trực tiếp không cần `HF_TOKEN` |
| **HF Model Revision (Commit SHA)** | `80164d176be1df83c1c6ded102ae222efa10d6fb` | `lastModified: 2026-11-27T07:16:22.000Z` |
| **HF Tokenizer ID / Revision** | `uitnlp/visobert` @ `80164d176be1df83c1c6ded102ae222efa10d6fb` | Chung repo với model; sử dụng tệp `sentencepiece.bpe.model` |
| **Tệp trọng số (`pytorch_model.bin`)** | `390,403,641` bytes (~372.32 MiB) | Git OID: `56cbd951f9b9a058ae92b3ea0d68080afd6506f7`<br>LFS SHA-256: `8ef3c6d188b41f4d39c2eb443e4019927ed861cfa2307557479ccee674dddd6d`<br>*(Không có bản `.safetensors`)* |
| **Tệp tokenizer (`sentencepiece.bpe.model`)** | `470,732` bytes (~459.70 KiB) | Git OID: `3dfebb2ce6a5433b734cb2bc74e1ff691de9f6f0`<br>LFS SHA-256: `02aaf05cda4db99e86b7c76eba6258867ce4d043da0fed19c87a7d46c8b53a65` |
| **Tệp cấu hình (`config.json`)** | `644` bytes | Git OID: `108292b8dce86826415a0ca6b4df69e6a232b3e1` |
| **Tệp tokenizer bị khuyết trên HF** | Không có `tokenizer_config.json`, `special_tokens_map.json`, `tokenizer.json` | Gây ra `model_max_length` không giới hạn khi nạp bằng `AutoTokenizer` |
| **GitHub Repository URL** | `https://github.com/qnamng/ViSoBERT.git` | Bản sao cục bộ tại [ViSoBERT/README.md](ViSoBERT/README.md) |
| **GitHub Repository Commit** | `a3bac47cea465f24eda2fad9a1b3720a740ecb0a` | Date: `2024-08-25 16:07:51 +0700` — Author: Quoc-Nam Nguyen (`Update README.md`)<br>**Lưu ý:** Repo GitHub chỉ có `README.md` và `LICENSE`, **không có** script pre-training/fine-tuning |

---

## 2. Môi Trường Thực Nghiệm, Phiên Bản Thư Viện và Hyperparameters Có Sẵn

### 2.1. Môi trường phần cứng & phiên bản thư viện thực tế (khi chạy smoke test)

| Thành phần | Giá trị thực tế trên máy chạy | Ghi chú yêu cầu môi trường |
| :--- | :--- | :--- |
| **Hệ điều hành** | `Windows-10-10.0.26300-SP0` | Cần thiết lập `PYTHONIOENCODING=utf-8` (hoặc `sys.stdout.reconfigure(encoding="utf-8")`) để in tiếng Việt & emoji trên console Windows |
| **CPU** | `12th Gen Intel(R) Core(TM) i5-12450H` (8 cores / 12 logical) | Đủ chạy inference smoke test trên batch nhỏ (< 1 giây / forward pass) |
| **GPU / CUDA** | Không có NVIDIA GPU (`torch.cuda.is_available() = False`) | Chạy bằng `--device cpu` |
| **RAM / Ổ đĩa trống (`C:`)** | `15.7 GB` RAM / `13.84 GB` trống | Tối thiểu cần ~1 GB ổ đĩa cho cache checkpoint + ~1.5 GB RAM cho FP32 inference |
| **Python** | `3.11.9` | `MSC v.1938 64 bit (AMD64)` |
| **PyTorch (`torch`)** | `2.14.1+cpu` | Bản CPU-only |
| **`transformers`** | `5.27.0` | **Lưu ý tương thích quan trọng:** `config.json` được lưu bởi `transformers 4.20.0`; bản `5.27.0` có lỗi chuyển đổi tokenizer sang `Unigram` (xem Mục 4) |
| **`sentencepiece`** | `0.2.3` | Bắt buộc theo `README.md` và cần thiết cho tokenizer BPE gốc |
| **`tokenizers`** | `0.23.3` | Backend của `transformers 5.27.0` |
| **`huggingface_hub`** | `2.7.0` | Tải checkpoint & cache cục bộ |
| **`protobuf` (`google.protobuf`)** | `7.37.0` | Hỗ trợ đọc mô hình SentencePiece protobuf |
| **`numpy` / `safetensors`** | `2.4.4` / `0.8.0` | Phụ thuộc tiêu chuẩn của `transformers` |

### 2.2. Hyperparameters có sẵn (từ `config.json` và Bài báo EMNLP 2023)

| Nhóm | Tham số | Giá trị công bố | Nguồn |
| :--- | :--- | :--- | :--- |
| **Model Config** | `architectures` / `model_type` | `["XLMRobertaForMaskedLM"]` / `"xlm-roberta"` | `uitnlp/visobert/config.json` |
| | `num_hidden_layers` / `hidden_size` / `num_attention_heads` / `intermediate_size` | `12` / `768` / `12` / `3072` (`gelu`) | `uitnlp/visobert/config.json` |
| | `vocab_size` / `max_position_embeddings` | `15004` / `514` (MSL kiến trúc: `512`) | `uitnlp/visobert/config.json` |
| | `layer_norm_eps` / `type_vocab_size` / `initializer_range` | `1e-12` / `2` / `0.02` | `uitnlp/visobert/config.json` |
| | `hidden_dropout_prob` / `attention_probs_dropout_prob` | `0.1` / `0.1` | `uitnlp/visobert/config.json` |
| | `bos_token_id` / `pad_token_id` / `eos_token_id` | `0` (`<s>`) / `1` (`<pad>`) / `2` (`</s>`) | `uitnlp/visobert/config.json` |
| | `torch_dtype` / `transformers_version` | `"float32"` / `"4.20.0"` | `uitnlp/visobert/config.json` |
| **Pre-training** *(tham chiếu bài báo)* | Dynamic MLM masking rate | `30%` | Paper Sec. 4.1 & 5.1 |
| | Optimizer / LR / Weight decay / Betas / Eps | `Adam`, `lr=5e-5`, `wd=0.01`, `(0.9, 0.99)`, `eps=1e-8` | Paper Appendix B, Table 6 |
| | Scheduler / Warmup / Batch / Seq len / Steps | `linear decay + warmup (1000)`, `batch=128`, `seq_len=128`, `1.2M steps` (12 epochs) | Paper Sec. 4.1 & Table 6 |
| | Phần cứng pre-training gốc | `2 × RTX 4090 (24GB)` (~3 ngày) | Paper Sec. 4.1 |
| **Fine-tuning** *(tham chiếu bài báo)* | Framework / Optimizer / LR / Batch / Seq len / Epochs | `simpletransformers 0.63.11`, `AdamW (eps=1e-8)`, `lr=2e-5`, `batch=40`, `max_seq_length=128`, `10 epochs` | Paper Sec. 4.1 |

---

## 3. Thực Thi Inference Smoke Test: Lệnh Chạy, Kết Quả, Runtime và Bằng Chứng Log

### 3.1. Script và lệnh tái hiện chính xác

- **Script kiểm thử:** [smoke_test_visobert.py](smoke_test_visobert.py)
- **Log đầy đủ lưu trên đĩa:** [smoke_test_run.log](smoke_test_run.log)
- **Kết quả định lượng dạng JSON:** [smoke_test_results.json](smoke_test_results.json)

**Lệnh thực thi (PowerShell tại `c:\Users\PC\Downloads\NLP-baitaplon`):**
```powershell
$env:PYTHONIOENCODING = "utf-8"
python smoke_test_visobert.py --model_id uitnlp/visobert --revision 80164d176be1df83c1c6ded102ae222efa10d6fb --max_length 128 --device cpu --save_json smoke_test_results.json 2>&1 | Tee-Object -FilePath smoke_test_run.log
```

### 3.2. Bảng tổng hợp kết quả chạy thực tế & Runtime (CPU `i5-12450H`)

| Hạng mục kiểm thử | Trạng thái | Tham số / Tensor Shape | Kiểm tra số học | Thời gian chạy (Cached Run) |
| :--- | :---: | :--- | :--- | :---: |
| **1. Tải `config.json`** | PASS | `XLMRobertaForMaskedLM`, `vocab=15004`, `max_pos=514` | Khớp 100% HF repo | `0.022s` |
| **2. Tải Tokenizer** | PASS *(có cảnh báo HF v5)* | `Native SPM BPE`: `15,000` SPM / `15,002` Fairseq (`<mask>=15001`) | Khớp `tokenization_xlm_roberta.py` v4.20.0 | `0.021s` (Native) / `0.996s` (HF5) |
| **3. Batch Tokenization (4 câu MXH)** | PASS | `input_ids`: `[4, 14]`, `attention_mask`: `[4, 14]` | Khớp Paper Table 1 (giữ nguyên emoji, teencode, không dấu) | `1.01 ms` |
| **4. `AutoModelForMaskedLM` (Batch 3 câu)** | PASS | `97,582,492` params; `logits`: `[3, 10, 15004]` (`float32`) | `NaN=False`, `Inf=False`; Top-1 `"hào quang rực <mask>"` = **`▁rỡ` (97.98%)** | Load: `9.084s` *(lần đầu tải 390MB: `20.990s`)*<br>Forward: **`274.55 ms`** |
| **5. `AutoModel` Base Encoder (Batch 4 câu)** | PASS | `97,565,952` params; `last_hidden_state`: `[4, 14, 768]`, `pooler_output`: `[4, 768]` | `NaN=False`, `Inf=False`; `mean=0.001585`, `std=0.978116`, `min=-10.7479`, `max=11.9257` | Load: `0.476s`<br>Forward: **`356.99 ms`** |
| **Tổng thời gian toàn bộ Smoke Test** | **EXIT_CODE=0** | Chạy hoàn chỉnh cả MLM + Encoder trên CPU | Không crash, không NaN/Inf | **`11.627s`** *(lần đầu có download: `28.981s`)* |

### 3.3. Kết quả dự đoán Masked LM (MLM) và trích xuất đặc trưng thực tế

| Câu đầu vào (`raw text`, `max_length=128`) | Top-3 dự đoán bằng **Native SentencePiece BPE** *(đúng chuẩn)* | Top-3 dự đoán bằng **`transformers 5.27.0` `AutoTokenizer`** *(bị chuyển sai sang Unigram)* |
| :--- | :--- | :--- |
| `hào quang rực <mask>` *(mẫu chính thức trên HF Widget)* | **`▁rỡ` (0.9798)**, `▁sáng` (0.0069), `▁lửa` (0.0066) | `▁:))` (0.0789), `▁:)))` (0.0495), `▁🤣` (0.0315) |
| `sản phẩm này dùng rất <mask> luôn 😍` | **`▁được` (0.4230)**, **`▁tốt` (0.2606)**, **`▁thích` (0.2374)** | `▁lắm` (0.3592), `▁quá` (0.1263), `▁ghê` (0.0602) |
| `hom nay troi dep qua <mask> oi` *(không dấu)* | **`▁chi` (0.3403)**, `▁em` (0.0781), `▁my` (0.0714) | `▁chi` (0.2364), `▁c` (0.0794), `▁my` (0.0622) |

### 3.4. Trích đoạn Log thực tế (nguyên văn từ [smoke_test_run.log](smoke_test_run.log))

```text
[2/5] Tokenizer check (HF AutoTokenizer: 0.996s | Native SPM BPE: 0.021s):
  HF AutoTokenizer : class=XLMRobertaTokenizer, is_fast=True, backend=Unigram, vocab_size=15002, model_max_length=1000000000000000019884624838656
  Native SPM BPE   : spm_pieces=15000, fairseq_vocab_size=15002, mask_token_id=15001

[3/5] Batch tokenization comparison (4 samples, native encode 1.01ms):
  Text         : hào quang rực rỡ  [match=False]
    Native BPE : ['▁hào', '▁quang', '▁rực', '▁rỡ'] (len=6)
    HF5 Unigram: ['▁h', 'ào', '▁qu', 'ang', '▁r', 'ực', '▁rỡ'] (len=9)
  Text         : e cảmơn anh 😍😍  [match=False]
    Native BPE : ['▁e', '▁cảm', 'ơn', '▁anh', '▁😍😍'] (len=7)
    HF5 Unigram: ['▁e', '▁cảm', 'ơn', '▁a', 'nh', '▁😍😍'] (len=8)
  Text         : d4y l4 vj du cko mot cau teencode  [match=False]
    Native BPE : ['▁d', '4', 'y', '▁l', '4', '▁vj', '▁du', '▁cko', '▁mot', '▁cau', '▁teen', 'code'] (len=14)
    HF5 Unigram: ['▁d', '4', 'y', '▁l', '4', '▁vj', '▁du', '▁c', 'ko', '▁m', 'ot', '▁c', 'au', '▁te', 'en', 'co', 'de'] (len=19)

[4/5] AutoModelForMaskedLM (XLMRobertaForMaskedLM, 97,582,492 params) loaded in 9.084s:
  Native SPM BPE forward: 274.55ms | logits=[3, 10, 15004] | NaN=False | Inf=False
  Prompt       : hào quang rực <mask>
    Native BPE : ▁rỡ (0.9798), ▁sáng (0.0069), ▁lửa (0.0066)
    HF5 Unigram: ▁:)) (0.0789), ▁:))) (0.0495), ▁🤣 (0.0315)

[transformers] XLMRobertaModel LOAD REPORT from: uitnlp/visobert
Key                       | Status     |
--------------------------+------------+-
lm_head.layer_norm.weight | UNEXPECTED |
lm_head.layer_norm.bias   | UNEXPECTED |
lm_head.bias              | UNEXPECTED |
lm_head.dense.weight      | UNEXPECTED |
lm_head.dense.bias        | UNEXPECTED |
pooler.dense.weight       | MISSING    |
pooler.dense.bias         | MISSING    |

[5/5] AutoModel (XLMRobertaModel, 97,565,952 params) loaded in 0.476s, forward in 356.99ms:
  last_hidden_state=[4, 14, 768] | pooler_output=[4, 768]
  Stats: mean=0.001585, std=0.978116, min=-10.747903, max=11.925662, NaN=False, Inf=False
  <s> (CLS) L2 norms: [26.7303, 26.6334, 26.9967, 26.854]
SMOKE TEST COMPLETED in 11.627s (inference-only)
EXIT_CODE=0
```

---

## 4. Cảnh Báo Kỹ Thuật, Lỗi Tương Thích Phát Hiện Thực Tế & Cách Tái Hiện

Mặc dù không có blocker cản trở việc tải và chạy inference checkpoint công khai, quá trình chạy thực tế trên `transformers 5.27.0` đã phát hiện **3 vấn đề kỹ thuật quan trọng** cần lưu ý khi sử dụng `uitnlp/visobert`:

> [!CAUTION]
> **Phát hiện 1 (Nghiêm trọng — Silent Tokenizer Degradation trên `transformers >= 5`):**
> - **Hiện tượng:** Khi chạy `AutoTokenizer.from_pretrained("uitnlp/visobert")` trên `transformers 5.27.0` — **ngay cả khi truyền `use_fast=False`** — thư viện vẫn ép nạp backend Rust `tokenizers.models.Unigram` (`is_fast=True`) vì `transformers v5` đã loại bỏ slow SentencePiece tokenizer cũ cho XLM-R.
> - **Nguyên nhân gốc rễ:** Tệp `sentencepiece.bpe.model` của `uitnlp/visobert` là **SentencePiece BPE** (`TrainerSpec.model_type = 2`, điểm số `-0.0 .. -14996.0` là hạng gộp BPE), không phải Unigram LM như `xlm-roberta-base`. Khi bộ giải mã Unigram Viterbi đọc hạng gộp BPE như log-probability, nó cắt vụn toàn bộ âm tiết tiếng Việt (`'hào quang rực rỡ'` $\rightarrow$ `['▁h', 'ào', '▁qu', 'ang', '▁r', 'ực', '▁rỡ']`), làm xác suất dự đoán từ đúng `▁rỡ` trong `'hào quang rực <mask>'` sụp đổ từ **97.98%** xuống **không còn trong top-5** (top-1 thành `▁:))` 7.89%) mà **không báo bất kỳ exception nào**.
> - **Lệnh tái hiện tối giản:**
>   ```powershell
>   python -c "from transformers import AutoTokenizer; t = AutoTokenizer.from_pretrained('uitnlp/visobert', use_fast=False); print(t.is_fast, type(t._tokenizer.model), t.tokenize('hào quang rực rỡ'))"
>   ```
>   *Kết quả thực tế:* `True <class 'tokenizers.models.Unigram'> ['▁h', 'ào', '▁qu', 'ang', '▁r', 'ực', '▁rỡ']`
> - **Cách khắc phục:** (1) Dùng `sentencepiece.SentencePieceProcessor` trực tiếp kèm ánh xạ Fairseq ID (`0=<s>, 1=<pad>, 2=</s>, 3=<unk>, spm_id+1, 15001=<mask>`) như lớp `NativeViSoBERTTokenizer` trong [smoke_test_visobert.py](smoke_test_visobert.py); hoặc (2) ghim phiên bản `transformers<5` (ví dụ `transformers==4.x`) và gọi `AutoTokenizer.from_pretrained("uitnlp/visobert", use_fast=False)`.

> [!WARNING]
> **Phát hiện 2 (Thiếu `tokenizer_config.json` $\rightarrow$ `model_max_length` không giới hạn):**
> - Thực tế đo được: `hf_tokenizer.model_max_length = 1000000000000000019884624838656`.
> - **Rủi ro:** Gọi `tokenizer(..., truncation=True)` mà quên `max_length` sẽ không cắt chuỗi dài hơn `512` và gây lỗi vượt chỉ số tại `position_embeddings(514, 768)`. Luôn truyền tường minh `max_length=128` (theo pre-training/fine-tuning của bài báo) hoặc `max_length <= 512`.

> [!NOTE]
> **Phát hiện 3 (`XLMRobertaModel` Load Report khi nạp bằng `AutoModel`):**
> - Checkpoint công khai lưu theo kiến trúc `XLMRobertaForMaskedLM`, do đó khi nạp bằng `AutoModel.from_pretrained('uitnlp/visobert')` sẽ có `5` khóa `lm_head.*` ở trạng thái `UNEXPECTED` (bỏ qua hợp lệ) và `2` khóa `pooler.dense.{weight,bias}` ở trạng thái `MISSING` (khởi tạo ngẫu nhiên).
> - **Hệ quả:** Không nên dùng trực tiếp `pooler_output` ở chế độ inference-only chưa fine-tune; nếu trích xuất đặc trưng không fine-tune, hãy dùng `last_hidden_state[:, 0, :]` hoặc mean pooling trên `last_hidden_state`.

---

## 5. Phân Biệt Inference-Only Smoke Test với Fine-Tuning và Pre-training Reproduction

Để đảm bảo tính trung thực khoa học theo tiêu chí nghiệm thu, bảng dưới đây phân định rạch ròi phạm vi đã chứng minh ở bước này so với tái lập huấn luyện:

| Tiêu chí | **Inference-Only Smoke Test** *(Đã hoàn thành ở báo cáo này)* | **Fine-Tuning Reproduction** *(Chưa thực hiện)* | **Pre-training Reproduction** *(Chưa thực hiện)* |
| :--- | :--- | :--- | :--- |
| **Mục tiêu** | Xác minh checkpoint công khai truy cập được, tải trọng số hợp lệ, tokenization chính xác và forward pass không lỗi số học | Tái lập kết quả F1/Accuracy trên 5 bộ benchmark MXH tiếng Việt (Paper Table 4) | Huấn luyện lại ViSoBERT từ đầu trên corpus 1GB MXH với Dynamic MLM 30% |
| **Cập nhật trọng số (Backprop)** | **Không** (`model.eval()`, `torch.no_grad()`) | **Có** (cập nhật toàn bộ encoder + classification/token head mới, 10 epochs) | **Có** (`1.2M steps`, 12 epochs, `batch_size=128`) |
| **Dữ liệu sử dụng** | Batch nhỏ 3–4 câu mẫu tiếng Việt MXH (`raw text`) | 5 bộ dữ liệu chuẩn có nhãn (UIT-VSMEC, UIT-ViHSD, SA-VLSP2016, ViSpamReviews, UIT-ViHOS — cần đăng ký quyền truy cập nghiên cứu) | Corpus 1GB không nén từ Facebook, TikTok, YouTube (Google Drive research-only) |
| **Mã nguồn chính thức** | Đủ để tự viết script suy luận ([smoke_test_visobert.py](smoke_test_visobert.py)) | Repo `qnamng/ViSoBERT` **không cung cấp** code fine-tuning (cần tự triển khai lại theo `simpletransformers 0.63.11` / PyTorch) | Repo `qnamng/ViSoBERT` **không cung cấp** code pre-training hay script train SentencePiece |
| **Yêu cầu phần cứng** | CPU laptop thường (`i5-12450H`, 15.7GB RAM) — chạy xong trong **~11.6 giây** | Khuyến nghị GPU (ví dụ T4/RTX 3090/4090) để huấn luyện 10 epochs trên 5 tập dữ liệu | Bắt buộc cụm GPU mạnh (`2 × RTX 4090 24GB` chạy ~3 ngày theo bài báo) |
| **Kết luận được phép rút ra** | Checkpoint `uitnlp/visobert` tồn tại công khai, toàn vẹn trọng số (`97.58M`), suy luận MLM đạt 97.98% cho mẫu chuẩn khi dùng đúng BPE tokenizer, và phát hiện lỗi tương thích `transformers v5` | Xác nhận hoặc bác bỏ các chỉ số Avg MF1 (`75.65%`) công bố trong bài báo | Xác nhận khả năng tái tạo toàn bộ trọng số checkpoint từ dữ liệu thô |
