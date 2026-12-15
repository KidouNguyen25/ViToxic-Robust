# NLP-34: Tái lập các mô hình cơ sở trên ViHOS (PhoBERT + XLM-RoBERTa + BiLSTM-CRF)

Triển khai tái lập và đánh giá thống nhất **3 họ mô hình** trên tập dữ liệu **ViHOS** (`O` / `B-T` / `I-T`, EACL 2023), tuân thủ protocol thực nghiệm của nhóm (**NLP-00**).

## Cấu trúc thư mục
- `configs/vihos_protocol.yaml` — Cấu hình protocol chung (seed, split chuẩn `8,844 / 1,106 / 1,106`, BIO mapping, hyperparameters cho PhoBERT, XLM-RoBERTa, BiLSTM-CRF, và bảng tham chiếu Paper EACL 2023 Table 3).
- `notebooks/ViHOS_All_Models_Colab.ipynb` — Notebook Colab đã nâng cấp: nạp & kiểm toán dữ liệu ViHOS (`vihos_manifest.json`), huấn luyện cả 3 mô hình với đo **Peak VRAM / runtime**, xuất **BIO 3×3 Confusion Matrix**, `<model_key>/training_summary.json`, bảng/biểu đồ so sánh, và đóng gói nhẹ `nlp34_vihos_results.zip`.
- `src/common.py` — Các hàm dùng chung thuần stdlib (metrics char-level ViHOS, BIO confusion matrix, đếm invalid BIO transitions `O -> I-T`, bảng tham chiếu Paper, JSON helpers).
- `src/generate_report.py` — Tổng hợp kết quả từ Colab/local ra báo cáo Markdown `artifacts/NLP-34_ViHOS_Reproduction_Report.md` (hỗ trợ cả chạy từng bước / từng mô hình lẻ và chạy đủ 3 mô hình).
- `tests/test_common.py`, `tests/test_generate_report.py` — Bộ unit test cho metrics BIO/char-level và trình sinh báo cáo Markdown.

## Cách chạy

### 1. Chạy unit test cục bộ (chỉ cần Python chuẩn)
```powershell
cd ViHOS
python -m unittest discover -s tests -v
```

### 2. Huấn luyện trên Google Colab
1. Mở [notebooks/ViHOS_All_Models_Colab.ipynb](notebooks/ViHOS_All_Models_Colab.ipynb) trên Google Colab (GPU T4).
2. Chạy tuần tự các cell (hoặc chọn từng mô hình trong `CONFIG["RUN_MODELS"]`).
3. Sau khi hoàn tất, tải file `/content/nlp34_vihos_results.zip` (hoặc từng file JSON theo bước như `vihos_manifest.json` và `<model_key>/training_summary.json`) và giải nén vào `ViHOS/outputs/colab_results/`.

### 3. Sinh báo cáo Markdown
```powershell
cd ViHOS
python -m src.generate_report --results-dir outputs/colab_results --output artifacts/NLP-34_ViHOS_Reproduction_Report.md
```
