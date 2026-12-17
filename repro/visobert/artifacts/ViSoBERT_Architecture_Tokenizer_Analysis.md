# Phân Tích Kiến Trúc (Architecture) và Tokenizer của ViSoBERT

> [!IMPORTANT]
> **Nguyên tắc nghiệm thu & độ tin cậy dữ liệu:** Toàn bộ thông số trong báo cáo này được trích xuất và đối chiếu trực tiếp từ 4 nguồn sơ cấp:
> 1. **Hugging Face Model Repository:** `uitnlp/visobert` (revision SHA `80164d176be1df83c1c6ded102ae222efa10d6fb`) — kiểm tra trực tiếp `config.json`, `README.md`, và giải mã nhị phân (protobuf `ModelProto`) tệp `sentencepiece.bpe.model`.
> 2. **Local GitHub Repository:** `https://github.com/qnamng/ViSoBERT.git` ([README.md](https://github.com/qnamng/ViSoBERT/blob/HEAD/README.md)).
> 3. **Bài báo gốc (EMNLP 2023):** Quoc-Nam Nguyen, Thang Chau Phan, Duc-Vu Nguyen, Kiet Van Nguyen (2023), *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*, Proceedings of EMNLP 2023, pp. 5191–5207 ([aclanthology.org/2023.emnlp-main.315](https://aclanthology.org/2023.emnlp-main.315/)).
> 4. **Mã nguồn Hugging Face `transformers` v4.20.0** (`tokenization_xlm_roberta.py`, trùng khớp `"transformers_version": "4.20.0"` trong `config.json`) và các nguồn chính thức của các encoder tham chiếu (`FacebookAI/xlm-roberta-base`, `vinai/phobert-base`, `vinai/phobert-base-v2`, `FPTAI/vibert-base-cased`, `Twitter/twhin-bert-base`, `jhu-clsp/bernice`).
>
> Không sử dụng tham số phỏng đoán; mọi điểm sai khác giữa bài báo và cấu hình kho lưu trữ đều được ghi nhận tường minh.

---

## 1. Tổng Quan Kho Lưu Trữ & Định Danh Mô Hình

| Hạng mục | Giá trị xác minh | Nguồn dẫn |
| :--- | :--- | :--- |
| **Model ID (Hugging Face)** | `uitnlp/visobert` | `https://huggingface.co/uitnlp/visobert` |
| **Commit SHA kiểm chứng** | `80164d176be1df83c1c6ded102ae222efa10d6fb` | Hugging Face API (`/api/models/uitnlp/visobert`) |
| **Danh sách tệp trong repo HF** | `.gitattributes`, `README.md`, `config.json`, `pytorch_model.bin`, `sentencepiece.bpe.model` | Hugging Face API (`siblings`) |
| **Tệp tokenizer bị khuyết trong repo HF** | Không có `tokenizer_config.json`, `special_tokens_map.json`, `tokenizer.json` | Hugging Face API (`siblings`) |
| **Pipeline tag / Library** | `fill-mask` / `transformers` (PyTorch) | HF model card & `config.json` |
| **Thư viện bắt buộc cài đặt** | `transformers`, `SentencePiece` | [README.md](https://github.com/qnamng/ViSoBERT/blob/HEAD/README.md?plain=1#L34-L40) |
| **Giấy phép (License)** | GNU AGPL v3.0 (chỉ phục vụ mục đích nghiên cứu theo bài báo & README) | HF `README.md` & Paper Abstract |

---

## 2. Sơ Đồ Kiến Trúc (Architecture) và Quy Trình Tokenization

### 2.1. Sơ đồ Quy trình Tokenization và Mã hóa Đầu vào (Input Encoding)

```mermaid
flowchart TD
    A["Van ban tho dau vao (Raw Vietnamese Social Media Text)\nKhong word segmentation, giu nguyen emoji, teencode, chu hoa/thuong"] --> B["SentencePiece Normalizer\nname = nmt_nfkc (precompiled_charsmap: 237,561 bytes)\nKhong lowercase; thay khoang trang bang ky hieu U+2581"]
    B --> C["SentencePiece BPE Tokenizer\nsentencepiece.bpe.model (model_type = 2: BPE)\n15,000 pieces (3 special + 14,997 normal, gom 709 emoji pieces)"]
    C --> D["Fairseq / XLMRobertaTokenizer ID Alignment\nfairseq_offset = +1 cho normal pieces (SPM 3..14999 -> ID 4..15000)\nBOS=0, PAD=1, EOS=2, UNK=3, MASK=15001 (Tong tokenizer vocab: 15,002)"]
    D --> E["Ghep Special Tokens & Cat chuoi (Truncation)\nCau don: BOS + X + EOS | Cap cau: BOS + A + EOS + EOS + B + EOS\nLuu y: Pretrain/Finetune dung max_length = 128; Kien truc toi da 512"]
    E --> F["Tao Input Tensors\ninput_ids: [B, L] | attention_mask: [B, L]\ntoken_type_ids: toan 0 (XLM-R khong dung segment khac nhau)"]
    F --> G["Position IDs Offset (RoBERTa/XLM-R)\npad_token_id = 1 -> token that nhan position_id tu 2 den L+1 (toi da 513)"]
    F --> H["Word Embeddings\nLookup (15004 x 768) - du 2 hang 15002..15003"]
    G --> I["Absolute Position Embeddings\nLookup (514 x 768)"]
    F --> J["Token Type Embeddings\nLookup (2 x 768, thuong truy cap hang 0)"]
    H --> K["Cong 3 vector Embedding (Sum)\n+ LayerNorm (eps = 1e-12) + Dropout (p = 0.1)"]
    I --> K
    J --> K
    K --> L["Hidden States dau vao H0: [B, L, 768]"]
```

### 2.2. Sơ đồ Kiến trúc Backbone (`XLMRobertaForMaskedLM` / `XLMRobertaModel`)

```mermaid
flowchart TD
    IN["Input Embeddings H0: [B, L, 768]"] --> L1

    subgraph ENC ["12 x Transformer Encoder Layers (L = 1..12, tong 85,054,464 tham so)"]
        direction TB
        L1["Multi-Head Self-Attention (Bidirectional)\n12 heads x 64 dims = 768\nQ, K, V, O projections + Attention Dropout (0.1)"]
        L1 --> L2["Residual Add + Post-LayerNorm\nDropout (0.1), eps = 1e-12"]
        L2 --> L3["Position-wise Feed-Forward Network (FFN)\nLinear (768 -> 3072) -> GELU -> Linear (3072 -> 768)"]
        L3 --> L4["Residual Add + Post-LayerNorm\nDropout (0.1), eps = 1e-12"]
    end

    L4 --> OUT["Contextualized Representations H12: [B, L, 768]"]

    OUT --> MLM1["Nhanh Pre-training: XLMRobertaForMaskedLM\nLM Head: Dense (768 -> 768) + GELU + LayerNorm (1e-12)\n+ Decoder Linear (768 -> 15004, tied weights voi Word Embeddings)"]
    MLM1 --> MLM2["Dynamic MLM Objective\nMasking rate = 30% (Section 4.1 & 5.1)\nCross-Entropy Loss tren cac vi tri MASK"]

    OUT --> DS1["Nhanh Downstream: AutoModel / XLMRobertaModel\nSequence Classification: Pooler (CLS token 0 -> Dense 768x768 + Tanh)\nhoac Token/Span Classification (ViHOS) / Feature Extraction (BiLSTM, BiGRU)"]
```

### 2.3. Minh họa quy trình Tokenization thực tế (dẫn chứng từ Paper Table 1 & `sentencepiece.bpe.model`)

- **Ví dụ từ `README.md` (`uitnlp/visobert`):**
  Đầu vào thô: `'hào quang rực rỡ'` $\rightarrow$ không qua bộ tách từ $\rightarrow$ SentencePiece `nmt_nfkc` + BPE $\rightarrow$ bọc `<s> ... </s>` (ID `0 ... 2`) $\rightarrow$ đưa vào `XLMRobertaModel`.
- **Ví dụ thực tế trên bình luận mạng xã hội (EMNLP 2023, Table 1, trang 5195):**
  - Câu thô: `e cảmơn anh 😍😍`
    - **ViSoBERT:** `<s>`, `"e"`, `"cảm"`, `"ơn"`, `"anh"`, `"😍"`, `"😍"`, `</s>` *(nhận diện và giữ nguyên emoji, tách đúng từ dính liền `"cảmơn"` thành `"cảm"`, `"ơn"`)*
    - **PhoBERT:** `<s>`, `"e"`, `"cả@@"`, `"m@@"`, `"ơn"`, `"anh"`, `<unk>`, `<unk>`, `</s>` *(vỡ từ dính liền thành subword nhỏ và mất hoàn toàn emoji thành `<unk>`)*
  - Câu thô (teencode): `d4y l4 vj du cko mot cau teencode`
    - **ViSoBERT:** `<s>`, `"d"`, `"4"`, `"y"`, `"l"`, `"4"`, `"vj"`, `"du"`, `"cko"`, `"mot"`, `"cau"`, `"teen"`, `"code"`, `</s>` *(12 content tokens; nhận nguyên cụm `"vj"`, `"cko"`, `"mot"`, `"cau"`, `"teen"`, `"code"`)*
    - **PhoBERT:** `<s>`, `"d@@"`, `"4@@"`, `"y"`, `"l@@"`, `"4"`, `"v@@"`, `"j"`, `"du"`, `"ck@@"`, `"o"`, `"mo@@"`, `"t"`, `"cau"`, `"te@@"`, `"en@@"`, `"code"`, `</s>` *(16 content tokens; phân mảnh mạnh)*

---

## 3. Bảng Tham Số Kiến Trúc Mô Hình (Model Parameters)

### 3.1. Toàn bộ tham số trong `config.json` (`uitnlp/visobert`)

| Nhóm | Tham số (`config.json`) | Giá trị | Ý nghĩa kỹ thuật & Ghi chú kiểm chứng | Nguồn |
| :--- | :--- | :--- | :--- | :--- |
| **Backbone** | `model_type` | `"xlm-roberta"` | Biến thể Encoder-only theo kiến trúc XLM-RoBERTa (Conneau et al., 2020) | `config.json`, Paper Sec. 3.2 |
| | `architectures` | `["XLMRobertaForMaskedLM"]` | Kiến trúc gốc lưu kèm Masked LM head | `config.json` |
| **Transformer** | `num_hidden_layers` | `12` | Số tầng Transformer Encoder (cỡ Base) | `config.json`, Paper Table 3 |
| | `hidden_size` | `768` | Kích thước vector ẩn $d_{\text{model}}$ | `config.json`, Paper Sec. 3.2 |
| | `num_attention_heads` | `12` | Số đầu Multi-Head Attention ($d_k = 768 / 12 = 64$) | `config.json`, Paper Table 3 |
| | `intermediate_size` | `3072` | Kích thước tầng ẩn FFN ($4 \times d_{\text{model}}$) | `config.json` |
| | `hidden_act` | `"gelu"` | Hàm kích hoạt Gaussian Error Linear Unit | `config.json` |
| **Regularization** | `hidden_dropout_prob` | `0.1` | Dropout cho embedding và đầu ra các tầng ẩn | `config.json`, Paper Table 6 |
| | `attention_probs_dropout_prob` | `0.1` | Dropout trên ma trận trọng số attention | `config.json`, Paper Table 6 |
| | `classifier_dropout` | `null` | Không ghi đè; dùng `hidden_dropout_prob` (`0.1`) khi phân loại | `config.json` |
| | `layer_norm_eps` | `1e-12` | Hằng số ổn định số học $\epsilon$ của LayerNorm (**khác `1e-5` ở XLM-R-base**) | `config.json` |
| | `initializer_range` | `0.02` | Độ lệch chuẩn khởi tạo trọng số (Truncated Normal) | `config.json` |
| **Embeddings** | `vocab_size` | `15004` | Số hàng ma trận Word Embeddings (xem mục 4.2 về đối chiếu `15000`/`15002`/`15004`) | `config.json` |
| | `max_position_embeddings` | `514` | Số hàng Position Embeddings; vì `pad_token_id = 1`, hỗ trợ tối đa **512** vị trí token (`2..513`) | `config.json`, Paper Table 3 |
| | `position_embedding_type` | `"absolute"` | Embedding vị trí tuyệt đối học được (learned absolute) | `config.json` |
| | `type_vocab_size` | `2` | Số hàng Token Type Embeddings (**khác `1` ở XLM-R-base**; tokenizer vẫn trả về toàn `0`) | `config.json` |
| **Token IDs** | `bos_token_id` | `0` | ID của token mở đầu chuỗi `<s>` | `config.json` |
| | `pad_token_id` | `1` | ID của token đệm `<pad>` (quyết định offset vị trí RoBERTa) | `config.json` |
| | `eos_token_id` | `2` | ID của token kết thúc chuỗi `</s>` | `config.json` |
| **Runtime** | `torch_dtype` | `"float32"` | Kiểu dữ liệu trọng số lưu trữ | `config.json` |
| | `use_cache` | `true` | Cờ cấu hình mặc định của HF config (không tác dụng khi chạy encoder-only) | `config.json` |
| | `transformers_version` | `"4.20.0"` | Phiên bản `transformers` tạo ra tệp config | `config.json` |

### 3.2. Phân rã chính xác tổng số tham số (tính từ `config.json`)

| Thành phần kiến trúc | Công thức tính | Số tham số chính xác | Tỷ trọng (`XLMRobertaModel`) |
| :--- | :--- | ---: | ---: |
| **Word Embeddings** | $15{,}004 \times 768$ | `11,523,072` | 11.81% |
| **Position Embeddings** | $514 \times 768$ | `394,752` | 0.40% |
| **Token Type Embeddings** | $2 \times 768$ | `1,536` | 0.002% |
| **Embedding LayerNorm** | $2 \times 768$ | `1,536` | 0.002% |
| *Tổng tầng Embeddings* | — | **`11,920,896`** (~11.92M) | **12.22%** |
| **12 × Transformer Encoder Layers** | $12 \times [4(768^2+768) + 2(768\times 3072) + 3072 + 768 + 4\times 768]$ | **`85,054,464`** (~85.05M) | **87.18%** |
| **Pooler (`XLMRobertaModel`)** | $768^2 + 768$ | `590,592` (~0.59M) | 0.61% |
| **Tổng `XLMRobertaModel` (Encoder + Pooler)** | Embeddings + 12 Layers + Pooler | **`97,565,952`** (**~97.57M**) | **100.00%** |
| **MLM Head (`XLMRobertaForMaskedLM`, tied weights)** | $(768^2 + 768) + 2\times 768 + 15{,}004$ | `607,132` (~0.61M) | — |
| **Tổng `XLMRobertaForMaskedLM` (không Pooler)** | Embeddings + 12 Layers + MLM Head | **`97,582,492`** (**~97.58M**) | — |

> [!NOTE]
> Con số tính toán chính xác (**97.57M / 97.58M**) khớp hoàn toàn với mức **~97M** mà nhóm tác giả công bố trong Paper Table 3 (trang 5196).

---

## 4. Phân Tích Tokenizer, Vocabulary, Special Tokens và Max Sequence Length

### 4.1. Bảng thông số Tokenizer (kiểm chứng trực tiếp từ `sentencepiece.bpe.model` & `tokenization_xlm_roberta.py` v4.20.0)

| Thuộc tính Tokenizer | Giá trị xác minh | Nguồn / Bằng chứng trực tiếp |
| :--- | :--- | :--- |
| **Lớp Tokenizer (Hugging Face)** | `XLMRobertaTokenizer` / `XLMRobertaTokenizerFast` | Khởi tạo từ `AutoTokenizer.from_pretrained('uitnlp/visobert')` khi `model_type = "xlm-roberta"` |
| **Tệp từ vựng** | `sentencepiece.bpe.model` (`470,732` bytes) | HF repo `uitnlp/visobert` |
| **Thuật toán subword** | **SentencePiece BPE** (`TrainerSpec.model_type = 2`) | Giải mã trực tiếp protobuf `ModelProto.trainer_spec` (`model_prefix = "m.bpe"`, điểm số là hạng gộp BPE: `-0.0, -1.0, ..., -14996.0`) |
| **Bộ chuẩn hóa (Normalizer)** | `nmt_nfkc` (`precompiled_charsmap`: `237,561` bytes) | Giải mã trực tiếp `ModelProto.normalizer_spec.name` |
| **Phân biệt hoa/thường (Casing)** | **Cased** (có phân biệt chữ hoa/thường) | 4,308 pieces chứa chữ hoa; 12,265 pieces chứa chữ thường trong `sentencepiece.bpe.model` |
| **Ký hiệu khoảng trắng** | `▁` (`U+2581`, Metaspace prefix) | 10,881 / 14,997 normal pieces bắt đầu bằng `▁` |
| **Phủ Emoji** | **709 pieces** chứa ký tự emoji (dải `U+2600–27BF`, `U+1F000–1FAFF`) | VD thực tế trong vocab: `▁😂` (SPM 342), `🤣🤣` (372), `😂😂` (588), `▁❤`, `▁😂😂😂` (1045), `❤️❤️`, `🥰🥰`, `👍👍`, `💩` (14999) |
| **Phủ Teencode & Không dấu** | Có sẵn trong từ vựng | VD thực tế trong vocab: `▁ko`, `▁dc`, `▁đc`, `▁vk`, `▁ck`, `▁mik`, `▁mk`, `▁vl`, `▁vcl`, `▁lol`, `▁haha`, `▁mng`, `▁ngta`, `▁trc`, `▁khong`, `▁duoc`, `▁choi`, `▁cuoi`, `▁dep`, `▁qua` |
| **Đầu vào mô hình (`model_input_names`)** | `["input_ids", "attention_mask"]` | `tokenization_xlm_roberta.py` (v4.20.0, dòng 135) |
| **Cấu trúc chuỗi sau mã hóa** | Câu đơn: `<s> X </s>` \| Cặp câu: `<s> A </s></s> B </s>` | `tokenization_xlm_roberta.py` (v4.20.0, dòng 202–226) |

### 4.2. Đối chiếu 3 con số Vocabulary Size (`15,000` vs `15,002` vs `15,004`)

Một chi tiết rất dễ gây nhầm lẫn nếu chỉ đọc bề mặt là sự khác nhau giữa ba con số kích thước từ vựng xuất hiện ở các nguồn khác nhau. Kiểm chứng trực tiếp cho thấy cả ba đều có cơ sở cụ thể:

| Mức độ | Giá trị | Giải thích có bằng chứng | Nguồn |
| :--- | :---: | :--- | :--- |
| **SentencePiece Model** | `15,000` | Tổng số piece trong `sentencepiece.bpe.model` (`0: <unk>`, `1: <s>`, `2: </s>`, `3..14999`: 14,997 normal pieces) | Protobuf `sentencepiece.bpe.model` (`TrainerSpec.vocab_size = 15000`); Paper Table 3 làm tròn `15K` |
| **Hugging Face Tokenizer** | `15,002` | `XLMRobertaTokenizer.vocab_size = len(sp_model) + fairseq_offset + 1 = 15000 + 1 + 1 = 15002` (chèn `<pad>` ở ID `1` và `<mask>` ở ID `15001`) | `tokenization_xlm_roberta.py` (v4.20.0, dòng 178–184, 282–283) & **Paper Appendix B Table 6** (`Vocab size: 15002`) |
| **Model Config / Embeddings** | `15,004` | Giá trị `"vocab_size": 15004` trong `config.json`; ma trận `word_embeddings` có 15,004 hàng (dư 2 hàng ở ID `15002` và `15003` mà tokenizer không bao giờ sinh ra) | `config.json` của `uitnlp/visobert` |

### 4.3. Bảng Special Tokens và Ánh xạ ID

Theo `tokenization_xlm_roberta.py` (v4.20.0, dòng 140–184) và `config.json`:

| Token | Vai trò trong `transformers` | SentencePiece ID | Fairseq / Model ID | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :---: | :--- |
| `<s>` | `bos_token`, `cls_token` | `1` (CONTROL) | **`0`** | Đặt ở đầu mọi chuỗi; biểu diễn vị trí 0 dùng cho Pooler / Sequence Classification |
| `<pad>` | `pad_token` | Không có (`-1`) | **`1`** | Chèn bởi lớp ánh xạ Fairseq; là mốc tính `position_ids` bắt đầu từ `2` |
| `</s>` | `eos_token`, `sep_token` | `2` (CONTROL) | **`2`** | Kết thúc chuỗi; lặp hai lần `</s></s>` khi phân tách cặp câu `A` và `B` |
| `<unk>` | `unk_token` | `0` (UNKNOWN) | **`3`** | Thay thế ký tự/token ngoài từ vựng (vì `byte_fallback` không bật trong `sentencepiece.bpe.model`) |
| *(Normal subwords)* | 14,997 subword pieces | `3 .. 14999` | **`4 .. 15000`** | Công thức ánh xạ: $\text{model\_id} = \text{spm\_id} + 1$ |
| `<mask>` | `mask_token` | Không có | **`15001`** | `AddedToken("<mask>", lstrip=True, rstrip=False)`, ID = `len(sp_model) + 1` |

### 4.4. Phân tách 3 tầng Max Sequence Length

| Tầng giới hạn | Giá trị | Nguồn & Hệ quả thực tế |
| :--- | :---: | :--- |
| **1. Giới hạn kiến trúc (Architectural Max Length)** | **512 tokens** | `config.json`: `max_position_embeddings = 514` trừ đi 2 vị trí `0` và `1` (`pad_token_id = 1`) $\rightarrow$ position IDs hợp lệ `2..513` (khớp `#MSL = 512` ở Paper Table 3). Câu đơn chứa tối đa 510 content tokens + `<s>` + `</s>`. |
| **2. Độ dài huấn luyện thực tế (Pre-training & Fine-tuning Length)** | **128 tokens** | Paper Section 4.1 & Appendix B Table 6: cả quá trình pre-training (1.2M steps) và fine-tuning trên 5 bài toán downstream đều dùng `sequence_length = 128`. Các vector position embedding ở vị trí `> 128` không được cập nhật trong giai đoạn pre-training của bài báo. |
| **3. Mặc định của `AutoTokenizer` khi thiếu `tokenizer_config.json`** | **Không tự giới hạn** (`VERY_LARGE_INTEGER`) | Repo `uitnlp/visobert` **không có** `tokenizer_config.json` và tên `"uitnlp/visobert"` không có trong từ điển `PRETRAINED_POSITIONAL_EMBEDDINGS_SIZES` của `XLMRobertaTokenizer`. |

> [!WARNING]
> **Lưu ý kỹ thuật khi lập trình với `uitnlp/visobert`:**
> Do thiếu `tokenizer_config.json`, nếu gọi `tokenizer(text, truncation=True)` mà **không truyền tường minh `max_length`** (ví dụ `max_length=128` theo thiết lập bài báo hoặc `max_length <= 512` theo giới hạn kiến trúc), tokenizer sẽ không cắt chuỗi dài hơn 512 và gây lỗi vượt chỉ số (*index out of range*) tại tầng `position_embeddings` của mô hình.

---

## 5. Tiền Xử Lý, Word Segmentation và Các Tham Số Huấn Luyện

### 5.1. Word Segmentation: KHÔNG sử dụng

ViSoBERT **không yêu cầu và không sử dụng** bước tách từ tiếng Việt (*word segmentation* như RDRSegmenter/VnCoreNLP nối âm tiết bằng dấu `_`). Có hai bằng chứng độc lập xác nhận điều này:

1. **Bằng chứng từ bài báo & mã nguồn mẫu:** Section 3.3 nêu rõ SentencePiece được huấn luyện trực tiếp trên văn bản thô (*raw texts*); Section 4.1 khẳng định không áp dụng tiền xử lý trên toàn bộ 5 tập downstream; mã nguồn ví dụ trong [README.md](https://github.com/qnamng/ViSoBERT/blob/HEAD/README.md?plain=1#L49) truyền thẳng chuỗi chưa tách từ `'hào quang rực rỡ'` vào `tokenizer(...)`.
2. **Bằng chứng từ tệp `sentencepiece.bpe.model`:** Trong toàn bộ 15,000 pieces của từ vựng, chỉ có đúng **12 pieces** chứa dấu gạch dưới `_`, và tất cả 12 pieces này đều là dấu câu hoặc emoticon ASCII (`'__'`, `'_-'`, `'▁_'`, `'▁-_-'`, `'____'`, `'_^'`, `'▁^_^'`, `'_.'`, `'▁._.'`, `'________'`, `'_='`, `'_'`) — **0 từ ghép tiếng Việt** dạng `thanh_niên` hay `sinh_viên`.

### 5.2. Tiền xử lý ở giai đoạn Pre-training vs Downstream / Inference

| Giai đoạn | Cách tiền xử lý | Chi tiết & Bằng chứng từ bài báo |
| :--- | :--- | :--- |
| **Tạo tập dữ liệu Pre-training** (1GB text không nén từ Facebook 01/2016–12/2022, TikTok 01/2020–12/2022, YouTube 01/2016–12/2022) | **Làm sạch nhiễu thô, giữ emoji** | Paper Section 3.1 (trang 5193): (1) loại bỏ *noncanonical texts*, (2) loại bỏ bình luận chứa *links*, (3) loại bỏ spam lặp lại quá mức & bình luận vô nghĩa, (4) loại bỏ bình luận chỉ chứa `@username`, (5) **giữ nguyên emoji**. |
| **Fine-tuning & Inference (khuyến nghị chính của bài báo)** | **Không tiền xử lý (Raw text)** | Paper Section 4.1 & 5.2: giữ nguyên văn bản thô, emoji, teencode, chữ hoa/thường và dấu thanh. Thực nghiệm chứng minh: chuyển emoji sang text làm ViSoBERT giảm trung bình `0.62% Acc / 0.55% WF1 / 0.78% MF1`; xóa emoji làm giảm `1.33% Acc / 1.32% WF1 / 1.42% MF1` (Table 5). Chuẩn hóa teencode cải thiện không đáng kể/không ổn định và còn làm giảm điểm trên ViSpamReviews (`-0.29% MF1`, Table 7) do mất tín hiệu kéo dài ký tự. |

### 5.3. Bảng siêu tham số Pre-training và Fine-tuning cần thiết (Paper Section 4.1, 5.1 & Appendix B Table 6)

| Giai đoạn | Tham số | Giá trị công bố | Nguồn |
| :--- | :--- | :--- | :--- |
| **Pre-training** | Mục tiêu (Objective) | Dynamic Masked Language Modeling (MLM) | Paper Sec. 3.2 & 4.1 |
| | Tỷ lệ che từ (Masking rate) | **30%** (tối ưu trong khảo sát 10%, 15%, 20%, 30%, 40%, 50%) | Paper Sec. 4.1 & 5.1 (Fig. 1) |
| | Optimizer & tham số | `Adam`, `lr = 5e-5`, `eps = 1e-8`, `betas = (0.9, 0.99)`, `weight_decay = 0.01` | Paper Appendix B, Table 6 |
| | LR Scheduler & Warmup | `linear decay and warmup`, `warmup_steps = 1000` | Paper Appendix B, Table 6 |
| | Sequence length / Batch size | `128` / `128` (gradient accumulation over 1 step) | Paper Sec. 4.1 & Table 6 |
| | Số bước / Epochs / Phần cứng | `1.2M steps`, `12 epochs`, ~3 ngày trên `2 × RTX 4090 (24GB)` | Paper Sec. 4.1 |
| | Dropout / Attention dropout | `0.1` / `0.1` | Paper Appendix B, Table 6 |
| **Fine-tuning** *(5 downstream tasks)* | Framework | `simpletransformers` v0.63.11 | Paper Sec. 4.1 (footnote 15) |
| | Optimizer / LR / Max length | `AdamW (eps = 1e-8)`, `lr = 2e-5`, `max_seq_length = 128` | Paper Sec. 4.1 |
| | Batch size / Epochs | `40` / `10 epochs` (chọn checkpoint tốt nhất theo dev) | Paper Sec. 4.1 |

> [!NOTE]
> **Ghi chú phản biện về tính nhất quán trong bài báo:** Mục 4.1 (trang 5194) viết *"When pretraining from scratch, we train the model for 1.2M steps in 12 epochs"*, trong khi mục *Ethics Statement* (trang 5200) lại ghi *"ViSoBERT is based on pre-training an existing pre-trained language model (i.e., XLM-R)"*. Dù cách diễn đạt giữa hai mục chưa nhất quán hoàn toàn, bằng chứng từ tệp `sentencepiece.bpe.model` (`15,000` BPE pieces thay vì `250,000` Unigram pieces của XLM-R) khẳng định chắc chắn rằng bộ tokenizer và toàn bộ ma trận embedding từ vựng được xây dựng và học mới hoàn toàn cho tiếng Việt mạng xã hội.

---

## 6. So Sánh Có Bằng Chứng với Các Encoder Tham Chiếu

Các encoder tham chiếu được lựa chọn theo 3 nhóm đối sánh có cơ sở thực nghiệm:
- **Nhóm kiến trúc gốc:** `FacebookAI/xlm-roberta-base` (kiến trúc `xlm-roberta` mà ViSoBERT kế thừa).
- **Nhóm đơn ngữ tiếng Việt:** `vinai/phobert-base`, `vinai/phobert-base-v2` (RoBERTa + fastBPE + word segmentation), và `FPTAI/vibert-base-cased` (BERT + WordPiece không word segmentation).
- **Nhóm chuyên biệt mạng xã hội đa ngữ:** `Twitter/twhin-bert-base` và `jhu-clsp/bernice`.

### 6.1. Bảng so sánh Nhóm Kiến trúc gốc & Đơn ngữ Tiếng Việt

| Tiêu chí | **ViSoBERT** (`uitnlp/visobert`) | **XLM-RoBERTa-base** (`FacebookAI/xlm-roberta-base`) | **PhoBERT-base** (`vinai/phobert-base`) | **PhoBERT-base-v2** (`vinai/phobert-base-v2`) | **viBERT-base-cased** (`FPTAI/vibert-base-cased`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`model_type`** | `xlm-roberta` (`config.json`) | `xlm-roberta` (`config.json`) | `roberta` (`config.json`) | `roberta` (HF API) | `bert` (`config.json`) |
| **Miền dữ liệu (Domain)** | MXH tiếng Việt (FB, TikTok, YT — 1GB) | Đa ngữ tổng quát (100 ngôn ngữ, CC100 2.5TB) | Tiếng Việt tổng quát (ViWiki + ViNews, 20GB) | Tiếng Việt mở rộng (20GB ViWiki/ViNews + 120GB OSCAR-2301 = 140GB) | Báo chí tiếng Việt (10GB Vietnamese News) |
| **Layers / Hidden / Heads / FFN** | `12 / 768 / 12 / 3072` | `12 / 768 / 12 / 3072` | `12 / 768 / 12 / 3072` | Kiến trúc `base` (VinAI README; `config.json` gated) | `12 / 768 / 12 / 3072` |
| **Position Embedding Type** | `absolute` | `absolute` | `absolute` | *Repo HF `gated: auto` (không đọc trực tiếp `config.json`)* | `absolute` (chuẩn BERT) |
| **`max_position_embeddings` / MSL** | `514` (MSL: **512**; pretrain **128**) | `514` (MSL: **512**) | `258` (MSL: **256**) | MSL: **256** (VinAI README) | `512` (`config.json`; Paper Table 3 ghi `#MSL = 256`) |
| **`layer_norm_eps`** | `1e-12` | `1e-05` | `1e-05` | *Repo HF `gated: auto`* | `1e-12` |
| **`type_vocab_size`** | `2` | `1` | `1` | *Repo HF `gated: auto`* | `2` |
| **`pad_token_id` / Special Tokens** | `1` (`<s>`, `<pad>`, `</s>`, `<unk>`, `<mask>`) | `1` (`<s>`, `<pad>`, `</s>`, `<unk>`, `<mask>`) | `1` (`<s>`, `<pad>`, `</s>`, `<unk>`, `<mask>`) | `<mask>` (HF API); *ID trong `config.json` gated* | `0` (`[PAD]=0`, `[UNK]=1`, `[CLS]=2`, `[SEP]=3`, `[MASK]=4`) |
| **Thuật toán Tokenizer** | **SentencePiece BPE** (`model_type = 2`, tiền tố `▁`) | **SentencePiece Unigram** (`tokenizer.json`, tiền tố `▁`) | **fastBPE** (`vocab.txt` + `bpe.codes`, hậu tố `@@`) | **fastBPE** (`vocab.txt` + `bpe.codes`, `siblings` HF API) | **WordPiece** (`vocab.txt`, hậu tố `##`, 12,189 subwords `##`) |
| **`vocab_size`** | **`15,004`** *(tokenizer: 15,002; SPM: 15,000)* | `250,002` (`config.json`) | `64,001` (`config.json`) | *Repo HF `gated: auto`* | **`38,168`** (`config.json` & `vocab.txt`; Paper Table 3 ghi `30K`) |
| **Phân biệt hoa/thường (Casing)** | Cased (4,308 pieces có chữ hoa) | Cased | Cased | Cased (theo hệ PhoBERT) | Cased (13,314 tokens có chữ hoa trong `vocab.txt`) |
| **Yêu cầu Word Segmentation** | **Không** (raw text; 0 từ ghép `_`) | **Không** (raw text) | **Có** (VnCoreNLP / RDRSegmenter, nối `_`) | **Có** (VnCoreNLP / RDRSegmenter, VinAI README) | **Không** (0 token chứa `_` trong `vocab.txt`) |
| **Phủ Emoji trong từ vựng** | **709 pieces** (kể cả chuỗi đa emoji) | Có trong vocab đa ngữ 250K | **Không** (emoji $\rightarrow$ `<unk>`) | *Không kiểm tra trực tiếp `vocab.txt` do `gated: auto`* | **0 emoji tokens** (kiểm chứng trực tiếp `vocab.txt`) |
| **Tham số tầng Embedding** | **`11.92M`** | `192.40M` | `49.35M` | *Repo HF `gated: auto`* | `29.71M` (`29,709,312`) |
| **Tham số 12 tầng Encoder** | `85.05M` | `85.05M` | `85.05M` | *Repo HF `gated: auto`* | `85.05M` (`85,054,464`) |
| **Tổng tham số (`Model` / công bố)** | **`97.57M`** (`97M`, Paper Table 3) | `278.04M` (`270M`, Paper Table 3) | `135.00M` (`135M`, Paper Table 3) | **`135M`** (VinAI GitHub README) | **`115.35M`** (`115,354,368` từ `config.json`) |
| **Avg MF1 trên 5 tác vụ MXH VN (Table 4)** | **`75.65%`** | `72.08%` (`-3.57`) | `72.81%` (`-2.84`) | *Không đánh giá trong EMNLP 2023 Table 4* | `71.57%` (`-4.08`) |

### 6.2. Bảng so sánh bổ sung với Nhóm Social Media Encoder Đa ngữ

| Tiêu chí | **ViSoBERT** (`uitnlp/visobert`) | **TwHIN-BERT-base** (`Twitter/twhin-bert-base`) | **Bernice** (`jhu-clsp/bernice`) |
| :--- | :--- | :--- | :--- |
| **`model_type` (`config.json`)** | `xlm-roberta` | `bert` | `xlm-roberta` |
| **Miền dữ liệu (Domain)** | MXH tiếng Việt (FB, TikTok, YT — 1GB) | Tweet đa ngữ (>100 ngôn ngữ, 7B tweets) | Tweet đa ngữ (2.5B tweets) |
| **Layers / Hidden / Heads / FFN** | `12 / 768 / 12 / 3072` | `12 / 768 / 12 / 3072` | `12 / 768 / 12 / 3072` |
| **Position Embedding Type** | `absolute` | `relative_key` | `absolute` |
| **`max_position_embeddings` / MSL** | `514` (MSL: **512**; pretrain **128**) | `512` (MSL pretrain: **128**, Paper Table 3) | `130` (MSL: **128**) |
| **`layer_norm_eps` / `type_vocab_size` / `pad_token_id`** | `1e-12` / `2` / `1` | `1e-12` / `2` / `0` | `1e-05` / `1` / `1` |
| **`vocab_size` (`config.json`)** | **`15,004`** *(tokenizer: 15,002; SPM: 15,000)* | `250,002` | `250,000` |
| **Custom Social Media Tokenizer** | **Có** (tiếng Việt MXH: FB/TikTok/YT) | Không (Paper Table 3) | Có (Twitter đa ngữ) |
| **Tổng tham số (Paper Table 3)** | **`97M`** *(tính chính xác: 97.57M)* | `135M–278M` | `270M` |
| **Avg MF1 trên 5 tác vụ MXH VN (Table 4)** | **`75.65%`** | `71.60%` (`-4.05`) | `72.49%` (`-3.16`) |

> [!NOTE]
> **Minh bạch về 2 phát hiện đối chiếu nguồn:**
> 1. **`vinai/phobert-base-v2`** trên Hugging Face đang ở trạng thái `gated: auto` (commit `86cd7fd4c148980922ac11a2cf5e257f2ba639e1`), nên các trường chi tiết trong `config.json` không đọc trực tiếp được; báo cáo chỉ ghi nhận những thông số công khai từ HF API (`model_type = "roberta"`, `RobertaForMaskedLM`, `bpe.codes`/`vocab.txt`, `mask_token = "<mask>"`) và bảng chính thức trên `VinAIResearch/PhoBERT` (`135M`, `base`, `Max length = 256`, `140GB = 20GB Wiki/News + 120GB OSCAR-2301`, bắt buộc VnCoreNLP word segmentation).
> 2. **`FPTAI/vibert-base-cased`**: Bài báo EMNLP 2023 (Table 3) ghi `#Vocab = 30K`, `#MSL = 256`, nhưng kiểm chứng trực tiếp `config.json` và `vocab.txt` trên Hugging Face cho thấy giá trị thực tế của mô hình phát hành là `vocab_size = 38,168` và `max_position_embeddings = 512`.

### 6.3. Tổng kết 6 điểm khác biệt cốt lõi có bằng chứng

1. **Tối ưu mạnh kích thước tham số nhờ thu gọn tầng Embedding (giữ nguyên năng lực Encoder):**
   - ViSoBERT, XLM-RoBERTa-base, PhoBERT-base và viBERT-base-cased đều có **chính xác `85,054,464` tham số** trong 12 tầng Transformer Encoder.
   - Nhờ thu gọn từ vựng chuyên biệt đơn ngữ xuống `15,004` thay vì `250,002` (XLM-R-base), `64,001` (PhoBERT-base) hay `38,168` (viBERT), ViSoBERT giảm tầng Embedding xuống còn **`11.92M`** (so với `192.40M` ở XLM-R-base, `49.35M` ở PhoBERT-base và `29.71M` ở viBERT) $\rightarrow$ giảm **64.9%** tổng tham số so với XLM-R-base, **27.7%** so với PhoBERT-base/v2 (`135M`), và **15.4%** so với viBERT (`115.35M`).
2. **Khác biệt bản chất thuật toán Tokenizer (`SentencePiece BPE` vs `SentencePiece Unigram` vs `fastBPE + Word Segmentation` vs `WordPiece`):**
   - Khác với `xlm-roberta-base` dùng **SentencePiece Unigram** (dù tên tệp cũng là `sentencepiece.bpe.model`), tệp `sentencepiece.bpe.model` của ViSoBERT sử dụng thuật toán **BPE** (`model_type = 2`).
   - Khác với `phobert-base` và `phobert-base-v2` phụ thuộc pipeline tách từ RDRSegmenter/VnCoreNLP (nối từ ghép bằng `_`) và `fastBPE` (hậu tố `@@`), ViSoBERT mã hóa trực tiếp **raw text** với tiền tố `▁`, loại bỏ lỗi lan truyền từ bộ tách từ trên bình luận MXH nhiều lỗi chính tả, thiếu khoảng trắng (`cảmơn`) hoặc teencode.
   - So với `FPTAI/vibert-base-cased` (cũng không dùng word segmentation, dùng WordPiece `##` trên 10GB báo chí), ViSoBERT có từ vựng gọn hơn (`15,002` vs `38,168`) nhưng phủ trực tiếp miền MXH thay vì báo chí chuẩn mực.
3. **Độ phủ đặc trưng mạng xã hội Việt Nam (Emoji, Teencode, Tiếng Việt không dấu):**
   - Kiểm chứng trực tiếp từ vựng xác nhận ViSoBERT có **709 emoji pieces** (kể cả chuỗi đa emoji như `▁😂😂😂`, `🤣🤣`, `❤️❤️`) cùng teencode (`▁ko`, `▁đc`, `▁mng`, `▁ngta`) và từ không dấu (`▁khong`, `▁duoc`, `▁choi`). Ngược lại, `FPTAI/vibert-base-cased` có **0 emoji tokens** trong `vocab.txt` và `vinai/phobert-base` ánh xạ emoji thành `<unk>` (Paper Table 1 & 10). Nhờ đó, ViSoBERT tạo chuỗi token ngắn nhất trên cả 5 tác vụ downstream (Paper Appendix A, Figure 2).
   - Khi loại bỏ 100% dấu thanh tiếng Việt (Paper Table 8), PhoBERT-large giảm mạnh `-18.60% MF1` trên UIT-VSMEC và `-13.86% MF1` trên SA-VLSP2016, trong khi ViSoBERT chỉ giảm `-7.40%` và `-4.84%` tương ứng.
4. **Khác biệt về quy mô & sự phù hợp miền dữ liệu (`1GB MXH thuần túy` vs `140GB tổng quát` của PhoBERT-base-v2 và `Twitter đa ngữ`):**
   - Dù `vinai/phobert-base-v2` mở rộng dữ liệu gấp 7 lần bản v1 lên `140GB` (`20GB Wiki/News + 120GB OSCAR-2301`), dữ liệu này vẫn thuộc web/tin tức tổng quát và tiếp tục ràng buộc pipeline VnCoreNLP word segmentation + `Max length = 256`. Trong khi đó, ViSoBERT chỉ cần `1GB` bình luận Facebook/TikTok/YouTube nhưng đánh trúng phân phối ngôn ngữ MXH Việt Nam (điều mà ngay cả `TwHIN-BERT` hay `Bernice` huấn luyện trên hàng tỷ tweet cũng thiếu do Twitter ít phổ biến tại Việt Nam — Paper Section 4.2).
5. **Khác biệt ở tham số cấu hình chi tiết (`config.json`):**
   - `layer_norm_eps = 1e-12` và `type_vocab_size = 2` của ViSoBERT trùng khớp với các mô hình gốc BERT (`FPTAI/vibert-base-cased`, `Twitter/twhin-bert-base`) nhưng khác với `xlm-roberta-base`, `phobert-base` và `bernice` (`layer_norm_eps = 1e-05`, `type_vocab_size = 1`).
   - Về độ dài chuỗi, `max_position_embeddings = 514` (MSL kiến trúc `512`) tương đương `xlm-roberta-base` và `vibert-base-cased` (`512`) và gấp đôi `phobert-base`/`phobert-base-v2` (`256`), nhưng giai đoạn pre-training thực tế của ViSoBERT lại chỉ dùng `sequence_length = 128` (tương đương độ dài pre-training của `Bernice` và `TwHIN-BERT`).
6. **Khác biệt về chiến lược Pre-training & Hiệu năng Downstream:**
   - ViSoBERT nâng tỷ lệ che từ động (dynamic MLM masking rate) lên **30%** (thay vì 15% truyền thống), đạt **Avg MF1 = `75.65%`** trên 5 tác vụ MXH tiếng Việt (không tiền xử lý), vượt trội so với `viBERT` (`71.57%`), `TwHIN-BERT-base` (`71.60%`), `XLM-R-base` (`72.08%`), `Bernice` (`72.49%`), `PhoBERT-base` (`72.81%`), và cả các phiên bản Large trong Paper Table 4.

---

## 7. Nguồn Dẫn (References)

1. Nguyen, Q.-N., Phan, T. C., Nguyen, D.-V., & Nguyen, K. V. (2023). *ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing*. Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023), pp. 5191–5207. https://aclanthology.org/2023.emnlp-main.315/
2. UITNLP — Hugging Face Model Repository `uitnlp/visobert` (`config.json`, `sentencepiece.bpe.model`, `README.md`, commit `80164d176be1df83c1c6ded102ae222efa10d6fb`). https://huggingface.co/uitnlp/visobert
3. ViSoBERT Official GitHub Repository (`qnamng/ViSoBERT`), bản sao cục bộ: [README.md](https://github.com/qnamng/ViSoBERT/blob/HEAD/README.md)
4. Hugging Face `transformers` v4.20.0 — `XLMRobertaTokenizer` implementation: `src/transformers/models/xlm_roberta/tokenization_xlm_roberta.py`. https://github.com/huggingface/transformers/blob/v4.20.0/src/transformers/models/xlm_roberta/tokenization_xlm_roberta.py
5. Reference Encoder Configs & Official Documentation:
   - `FacebookAI/xlm-roberta-base`: `config.json`, `tokenizer_config.json`, `tokenizer.json` (https://huggingface.co/FacebookAI/xlm-roberta-base)
   - `vinai/phobert-base`: `config.json`, `tokenization_phobert.py`, `vocab.txt` (https://huggingface.co/vinai/phobert-base)
   - `vinai/phobert-base-v2`: HF API metadata (commit `86cd7fd4c148980922ac11a2cf5e257f2ba639e1`, `gated: auto`) & VinAIResearch/PhoBERT Official GitHub README (https://github.com/VinAIResearch/PhoBERT)
   - `FPTAI/vibert-base-cased`: `config.json`, `vocab.txt` (https://huggingface.co/FPTAI/vibert-base-cased) & Tran et al. (2020), PACLIC 34
   - `Twitter/twhin-bert-base`: `config.json` (https://huggingface.co/Twitter/twhin-bert-base)
   - `jhu-clsp/bernice`: `config.json` (https://huggingface.co/jhu-clsp/bernice)
