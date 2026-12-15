# NLP-15: Tái lập ViHateT5 trên ViHSD

Triển khai tái lập mô hình **ViHateT5** trên tập dữ liệu **ViHSD** (`CLEAN` / `OFFENSIVE` / `HATE`), tuân thủ protocol thực nghiệm của nhóm (**NLP-8**, **NLP-10**, **NLP-27..31**).

## Cấu trúc thư mục
- `configs/vihsd_protocol.yaml` — Cấu hình protocol chung (seed, label mapping, task prefix, hyperparameters).
- `src/common.py` — Load ViHSD, chuẩn hóa đầu ra sinh văn bản, tính Macro-F1 / per-class metrics / confusion matrix, đo peak VRAM (`torch.cuda.max_memory_allocated`).
- `src/audit_dataset.py` — Kiểm toán split ViHSD (24,048 / 2,672 / 6,680), kiểm tra trùng lặp/leakage và phân bố độ dài token.
- `src/evaluate.py` — Đánh giá checkpoint (`tarudesu/ViHateT5-base-HSD` hoặc checkpoint fine-tune cục bộ) trên `validation` và `test`.
- `src/train_vihatet5.py` — Fine-tune đơn nhiệm `tarudesu/ViHateT5-base` trên ViHSD (chọn checkpoint theo `validation` Macro-F1, đánh giá 1 lần trên `test`).
- `src/generate_report.py` — Tổng hợp kết quả ra báo cáo Markdown `artifacts/NLP-15_ViHateT5_Reproduction_Report.md`.

## Cách chạy
```powershell
.venv\Scripts\python -m unittest discover -s tests
.venv\Scripts\python -m src.audit_dataset
.venv\Scripts\python -m src.evaluate --model tarudesu/ViHateT5-base-HSD --output-dir outputs/vihatet5_base_hsd_ref --model-role published_multitask_hsd
.venv\Scripts\python -m src.train_vihatet5 --output-dir outputs/vihatet5_vihsd_st
.venv\Scripts\python -m src.generate_report
```
