"""Generate structured Markdown report for NLP-15 from local and Colab experiment outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_optional(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _render_split_block(title: str, split_data: dict[str, Any]) -> list[str]:
    m = split_data["metrics"]
    tel = split_data["telemetry"]
    if "generation_audit" in split_data:
        aud = split_data["generation_audit"]
        invalid_str = (
            f"`{aud['invalid_count']}` "
            f"(exact match: `{aud['exact_match_count']}/{split_data['num_samples']}`)"
        )
    else:
        invalid_str = f"`{split_data.get('invalid_outputs', 0)}`"

    sps = tel.get("samples_per_second")
    sps_str = f" (`{sps} samples/s`)" if sps is not None else ""

    lines = [
        f"#### {title} (n={split_data['num_samples']})",
        f"- **Macro-F1 (metric chính):** `{_fmt_pct(m['macro_f1'])}`",
        f"- **Weighted-F1:** `{_fmt_pct(m['weighted_f1'])}` | **Accuracy:** `{_fmt_pct(m['accuracy'])}`",
        f"- **Peak VRAM (allocated / reserved):** `{tel['peak_allocated_mb']} MB` / `{tel['peak_reserved_mb']} MB`",
        f"- **Runtime:** `{tel['runtime_seconds']}s`{sps_str}",
        f"- **Invalid / non-standard generations:** {invalid_str}",
        "",
        "| Class | Precision | Recall | F1-score | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for cls in ["CLEAN", "OFFENSIVE", "HATE"]:
        c = m["per_class"][cls]
        lines.append(
            f"| {cls} | {_fmt_pct(c['precision'])} | {_fmt_pct(c['recall'])} | {_fmt_pct(c['f1'])} | {c['support']} |"
        )
    lines.append("")
    cm = m["confusion_matrix"]
    labels = cm["labels"]
    matrix = cm["matrix"]
    lines.append("Confusion Matrix (rows = true, cols = pred):")
    lines.append("")
    lines.append("| True \\ Pred | " + " | ".join(labels) + " |")
    lines.append("|---|---:|---:|---:|")
    for lbl, row in zip(labels, matrix):
        lines.append(f"| **{lbl}** | " + " | ".join(str(x) for x in row) + " |")
    lines.append("")
    return lines


def generate_markdown_report(
    manifest_path: Path,
    ref_local_path: Path,
    ref_colab_path: Path,
    st_summary_path: Path,
    st_local_eval_path: Path,
    output_path: Path,
) -> Path:
    """Compile dataset audit, reference evals, and single-task fine-tuning into Markdown."""
    manifest = _load_optional(manifest_path)
    ref_local = _load_optional(ref_local_path)
    ref_colab = _load_optional(ref_colab_path)
    st_summary = _load_optional(st_summary_path)
    st_local_eval = _load_optional(st_local_eval_path)

    lines: list[str] = [
        "# NLP-15: Báo cáo Tái lập ViHateT5 trên ViHSD",
        "",
        "## 1. Tuân thủ Protocol thực nghiệm (NLP-8, NLP-29, NLP-31)",
        "- **Bài toán & Nhãn:** Phân loại 3 lớp trên `ViHSD` (`0 -> CLEAN`, `1 -> OFFENSIVE`, `2 -> HATE`).",
        "- **Task Prefix:** `\"hate-speech-detection: \" + free_text`.",
        "- **Split & Data Hygiene:** Giữ nguyên split gốc `sonlam1102/vihsd` (`24,048` train / `2,672` validation / `6,680` test). Không dùng nhãn AI của VOZ-HSD để fine-tune downstream; không trộn ViCTSD hoặc ViHOS.",
        "- **Chọn Checkpoint:** Chọn checkpoint tốt nhất hoàn toàn dựa trên `Macro-F1` của tập `validation` (dev). Tập `test` chỉ đánh giá 1 lần sau khi chốt mô hình.",
        "- **Tách biệt Multi-task vs Single-task (NLP-29):** Đánh giá riêng checkpoint đa nhiệm công bố sẵn (`tarudesu/ViHateT5-base-HSD`, đã học cả ViHSD + ViCTSD + ViHOS) và kết quả fine-tune đơn nhiệm từ `tarudesu/ViHateT5-base` trên riêng ViHSD để đối chứng công bằng với PhoBERT / ViSoBERT.",
        "",
    ]

    if manifest:
        env = manifest["environment"]
        lines.extend(
            [
                "## 2. Môi trường phần cứng cục bộ & Kiểm toán dữ liệu ViHSD",
                f"- **GPU cục bộ:** `{env.get('gpu_name')}` (Total VRAM: `{env.get('gpu_total_vram_mb')} MB`), CUDA `{env.get('cuda_version')}`, `bf16_supported={env.get('bf16_supported')}`",
                f"- **Phần mềm:** Python `{env.get('python')}`, PyTorch `{env.get('torch')}`, Transformers `{env.get('transformers')}`, Datasets `{env.get('datasets')}`",
                "",
                "| Split | Rows | Empty/Null | Intra-dups | CLEAN | OFFENSIVE | HATE | Token <=256 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sp in ["train", "validation", "test"]:
            s = manifest["splits"][sp]
            ld = s["label_distribution"]
            lines.append(
                f"| {sp} | {s['num_rows']} | {s['null_or_empty_text']} | {s['intra_split_duplicates']} | "
                f"{ld['CLEAN']['count']} ({_fmt_pct(ld['CLEAN']['ratio'])}) | "
                f"{ld['OFFENSIVE']['count']} ({_fmt_pct(ld['OFFENSIVE']['ratio'])}) | "
                f"{ld['HATE']['count']} ({_fmt_pct(ld['HATE']['ratio'])}) | "
                f"{s['token_length']['pct_le_256']}% |"
            )
        ov = manifest["cross_split_overlap_normalized"]
        lines.extend(
            [
                "",
                f"- **Cross-split normalized text overlap:** train∩val=`{ov['train_validation_overlap']}`, train∩test=`{ov['train_test_overlap']}`, val∩test=`{ov['validation_test_overlap']}`",
                "",
            ]
        )

    if ref_local or ref_colab:
        lines.extend(
            [
                "## 3. Đánh giá đối chứng Checkpoint Đa nhiệm Công bố (`tarudesu/ViHateT5-base-HSD`)",
                "> **Lưu ý (NLP-29):** Checkpoint này được tác giả fine-tune đa nhiệm (ViHSD + ViCTSD + ViHOS), không tương đương trực tiếp với fine-tune đơn nhiệm.",
                "",
            ]
        )
    if ref_local:
        lines.append(f"### 3.1. Chạy cục bộ trên RTX 3050 (`{ref_local['precision']}`, `batch_size={ref_local['batch_size']}`)")
        for sp in ["validation", "test"]:
            if sp in ref_local["splits"]:
                lines.extend(_render_split_block(f"ViHateT5-base-HSD (Local RTX 3050, FP32) — {sp}", ref_local["splits"][sp]))
    if ref_colab:
        lines.append(f"### 3.2. Chạy trên Google Colab (`{ref_colab['precision']}`, `batch_size=64`)")
        for sp in ["validation", "test"]:
            if sp in ref_colab["splits"]:
                lines.extend(_render_split_block(f"ViHateT5-base-HSD (Colab, {ref_colab['precision']}) — {sp}", ref_colab["splits"][sp]))

    if st_summary:
        hp = st_summary["hyperparameters"]
        bs = hp.get("per_device_train_batch_size", hp.get("batch_size"))
        ga = hp.get("gradient_accumulation_steps", hp.get("grad_accum"))
        eff_bs = hp.get("effective_batch_size", bs * ga)
        lr = hp.get("learning_rate", hp.get("lr"))
        epochs = hp.get("num_epochs", hp.get("epochs"))
        max_len = hp.get("max_source_length", hp.get("max_source_len"))
        prec = hp.get("precision", st_summary.get("precision"))
        total_sec = st_summary.get("total_train_eval_seconds", st_summary.get("total_seconds"))

        lines.extend(
            [
                "## 4. Tái lập Fine-tuning Đơn nhiệm (`tarudesu/ViHateT5-base` trên ViHSD — Google Colab)",
                f"- **Seed:** `{st_summary['seed']}` | **LR:** `{lr}` | **Epochs:** `{epochs}` | **Effective Batch Size:** `{eff_bs}` (`{bs} × {ga}`)",
                f"- **Precision:** `{prec}` | **Max source len:** `{max_len}`",
                f"- **Best Epoch (theo dev Macro-F1):** `Epoch {st_summary['best_epoch']}` (`dev Macro-F1 = {_fmt_pct(st_summary['best_dev_macro_f1'])}`) | **Tổng thời gian train+val:** `{total_sec}s`",
                "",
                "| Epoch | Train Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Macro-F1 | Dev Acc |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ep in st_summary["epoch_history"]:
            lines.append(
                f"| {ep['epoch']} | {ep['train_loss']:.4f} | {ep['train_seconds']} | "
                f"{ep['train_peak_vram']['peak_allocated_mb']} | "
                f"{_fmt_pct(ep['dev_macro_f1'])} | {_fmt_pct(ep['dev_accuracy'])} |"
            )
        lines.append("")
        fe = st_summary["final_evaluation"]
        for sp in ["validation", "test"]:
            if sp in fe["splits"]:
                lines.extend(
                    _render_split_block(
                        f"Single-task ViHateT5-base (Best Epoch {st_summary['best_epoch']}, Colab {prec}) — {sp}",
                        fe["splits"][sp],
                    )
                )

    if st_local_eval:
        lines.append("### 4.1. Kiểm chứng lại checkpoint `best_model_st` trên GPU cục bộ RTX 3050")
        for sp in ["validation", "test"]:
            if sp in st_local_eval["splits"]:
                lines.extend(
                    _render_split_block(
                        f"Single-task ViHateT5-base (Local RTX 3050 verify, {st_local_eval['precision']}) — {sp}",
                        st_local_eval["splits"][sp],
                    )
                )

    lines.extend(
        [
            "## 5. So sánh tổng hợp với số liệu Paper (ACL 2024)",
            "| Mô hình / Thiết lập | Bản chất | ViHSD Test Macro-F1 | Peak VRAM / Ghi chú |",
            "|---|---|---:|---|",
            "| ViHateT5-base-HSD (Paper ACL 2024) | Đa nhiệm (công bố bởi tác giả) | 68.67% | NVIDIA A6000, batch=32, max_len=256 |",
        ]
    )
    if ref_local and "test" in ref_local["splits"]:
        t = ref_local["splits"]["test"]
        lines.append(
            f"| `tarudesu/ViHateT5-base-HSD` (Local RTX 3050) | Đa nhiệm (inference FP32) | {_fmt_pct(t['metrics']['macro_f1'])} | Peak VRAM `{t['telemetry']['peak_allocated_mb']} MB`, `{t['telemetry']['runtime_seconds']}s` |"
        )
    if ref_colab and "test" in ref_colab["splits"]:
        t = ref_colab["splits"]["test"]
        lines.append(
            f"| `tarudesu/ViHateT5-base-HSD` (Colab) | Đa nhiệm (inference {ref_colab['precision']}) | {_fmt_pct(t['metrics']['macro_f1'])} | Peak VRAM `{t['telemetry']['peak_allocated_mb']} MB`, `{t['telemetry']['runtime_seconds']}s` |"
        )
    if st_summary and "test" in st_summary["final_evaluation"]["splits"]:
        t = st_summary["final_evaluation"]["splits"]["test"]
        best_ep_vram = st_summary["epoch_history"][st_summary["best_epoch"] - 1]["train_peak_vram"]["peak_allocated_mb"]
        lines.append(
            f"| `tarudesu/ViHateT5-base` → ViHSD (Colab FT) | Đơn nhiệm trên ViHSD (Best Epoch {st_summary['best_epoch']}) | {_fmt_pct(t['metrics']['macro_f1'])} | Train peak `{best_ep_vram} MB`, Test eval `{t['telemetry']['peak_allocated_mb']} MB` |"
        )
    lines.extend(
        [
            "| ViSoBERT (Paper ACL 2024) | Đơn nhiệm (đối chứng trong paper) | 67.71% | Chưa chạy tái lập cục bộ (NLP-14) |",
            "| PhoBERT_v2 (Paper ACL 2024) | Đơn nhiệm (đối chứng trong paper) | 66.60% | Chưa chạy tái lập cục bộ (NLP-13) |",
            "",
            "## 6. Ghi nhận kỹ thuật & Sai lệch so với kế hoạch ban đầu (NLP-31)",
            "- **Thử nghiệm fine-tune cục bộ trên RTX 3050 6 GB (`bf16`):** Với `batch_size=4 × grad_accum=8`, Epoch 1 đạt `dev Macro-F1 = 66.38%`, `peak_VRAM = 2,705.61 MB`, thời gian `1,550.3s` (~25.8 phút/epoch). Với `batch_size=8 × 4` bị chạm ngưỡng VRAM khả dụng do Windows/trình duyệt chiếm ~1.7 GB gây WDDM paging chậm.",
            "- **Chạy đủ 4 epochs trên Google Colab (`bf16`, `16 × 2 = 32`):** Hoàn tất 4 epochs trong `1,015.27s` (~16.9 phút), peak VRAM train `4,984.87 MB`, đạt đỉnh ở Epoch 2 (`dev Macro-F1 = 70.70%`, `test Macro-F1 = 67.98%`).",
            "- **Đo độ bền & tập temporal (NLP-16, NLP-19):** Báo cáo này mới đo trên split gốc ViHSD; bước temporal test và robustness slices sẽ thực hiện riêng ở NLP-16/NLP-19 theo đúng protocol NLP-8.",
            "",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NLP-15 Markdown report.")
    parser.add_argument("--manifest", type=Path, default=Path("artifacts/vihsd_manifest.json"))
    parser.add_argument(
        "--ref-local", type=Path, default=Path("outputs/vihatet5_base_hsd_ref/eval_report.json")
    )
    parser.add_argument(
        "--ref-colab", type=Path, default=Path("outputs/colab_results/ref_hsd_eval_report.json")
    )
    parser.add_argument(
        "--st-summary", type=Path, default=Path("outputs/colab_results/st_training_summary.json")
    )
    parser.add_argument(
        "--st-local-eval",
        type=Path,
        default=Path("outputs/vihatet5_vihsd_st_verify/eval_report.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/NLP-15_ViHateT5_Reproduction_Report.md"),
    )
    args = parser.parse_args()
    out = generate_markdown_report(
        args.manifest,
        args.ref_local,
        args.ref_colab,
        args.st_summary,
        args.st_local_eval,
        args.output,
    )
    print(f"Generated report: {out}")


if __name__ == "__main__":
    main()
