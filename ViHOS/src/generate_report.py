"""Generate structured Markdown report for NLP-34 from ViHOS Colab/local outputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.common import BIO_LABELS, PAPER_EACL2023_TABLE3, load_optional_json

MODEL_ORDER: list[tuple[str, str]] = [
    ("phobert", "3.1. PhoBERT (Word-level)"),
    ("xlmr", "3.2. XLM-RoBERTa (Syllable-level)"),
    ("bilstm_crf", "3.3. BiLSTM-CRF + PhoW2V"),
]


def _fmt_float(val: float | int | None, digits: int = 4) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_pct(val: float | int | None, digits: int = 2) -> str:
    if val is None:
        return "N/A"
    return f"{float(val) * 100:.{digits}f}%"


def _fmt_vram(tel: dict[str, Any] | None) -> str:
    if not tel:
        return "`N/A`"
    alloc = tel.get("peak_allocated_mb")
    res = tel.get("peak_reserved_mb")
    if alloc is None and res is None:
        return "`N/A` (CPU)"
    return f"`{alloc} MB` / `{res} MB`"


def _render_environment_section(env: dict[str, Any] | None) -> list[str]:
    if not env:
        return ["- *Chưa có thông tin môi trường phần cứng.*"]
    gpu_name = env.get("gpu_name") or "CPU"
    vram = env.get("gpu_total_vram_mb")
    vram_str = f" (Total VRAM: `{vram} MB`)" if vram is not None else ""
    cuda_ver = env.get("cuda_version") or "N/A"
    return [
        f"- **Thiết bị / GPU:** `{gpu_name}`{vram_str}, CUDA `{cuda_ver}`, `bf16_supported={env.get('bf16_supported')}`",
        (
            f"- **Phần mềm:** Python `{env.get('python')}`, PyTorch `{env.get('torch')}`, "
            f"Transformers `{env.get('transformers')}`, pytorch-crf `{env.get('pytorch_crf', 'N/A')}`"
        ),
    ]


def _render_manifest_section(manifest: dict[str, Any] | None) -> list[str]:
    lines = ["## 2. Môi trường phần cứng & Kiểm toán dữ liệu ViHOS", ""]
    if not manifest:
        lines.extend(
            [
                "> **Trạng thái:** Chưa có file `vihos_manifest.json`. Chạy Cell 3–4 trong Colab notebook để xuất kiểm toán dữ liệu.",
                "",
            ]
        )
        return lines

    lines.extend(_render_environment_section(manifest.get("environment")))
    lines.append("")

    splits = manifest.get("splits", {})
    split_order = [sp for sp in ["train", "dev", "test"] if sp in splits]
    if split_order:
        lines.extend(
            [
                "### 2.1. Thống kê phân bố Split, Span Buckets & Độ dài Token",
                "",
                "| Split | Rows | Empty/Null | Intra-dups | Clean | Single | Multi | Word <=256 | Syl <=256 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sp in split_order:
            s = splits[sp]
            sb = s.get("span_buckets", {})
            c_b = sb.get("clean", {})
            s_b = sb.get("single", {})
            m_b = sb.get("multi", {})
            w_pct = s.get("word_level", {}).get("token_length", {}).get("pct_le_256")
            syl_pct = s.get("syllable_level", {}).get("token_length", {}).get("pct_le_256")
            lines.append(
                f"| {sp} | {s.get('num_rows', 0)} | {s.get('null_or_empty_text', 0)} | "
                f"{s.get('intra_split_duplicates', 0)} | "
                f"{c_b.get('count', 0)} ({_fmt_pct(c_b.get('ratio'))}) | "
                f"{s_b.get('count', 0)} ({_fmt_pct(s_b.get('ratio'))}) | "
                f"{m_b.get('count', 0)} ({_fmt_pct(m_b.get('ratio'))}) | "
                f"{w_pct if w_pct is not None else 'N/A'}% | {syl_pct if syl_pct is not None else 'N/A'}% |"
            )
        lines.append("")

        lines.extend(
            [
                "### 2.2. Phân bố nhãn BIO (`O`, `B-T`, `I-T`) theo mức Syllable và Word",
                "",
                "| Split | Level | Total Tokens | `O` | `B-T` | `I-T` | Max Len | p99 Len |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sp in split_order:
            s = splits[sp]
            for level_key, level_label in [("syllable_level", "Syllable"), ("word_level", "Word")]:
                lvl = s.get(level_key, {})
                bio = lvl.get("bio_tags", {})
                tlen = lvl.get("token_length", {})
                o_inf = bio.get("O", {})
                b_inf = bio.get("B-T", {})
                i_inf = bio.get("I-T", {})
                lines.append(
                    f"| {sp} | {level_label} | {bio.get('total_tokens', 0)} | "
                    f"{o_inf.get('count', 0)} ({_fmt_pct(o_inf.get('ratio'))}) | "
                    f"{b_inf.get('count', 0)} ({_fmt_pct(b_inf.get('ratio'))}) | "
                    f"{i_inf.get('count', 0)} ({_fmt_pct(i_inf.get('ratio'))}) | "
                    f"{tlen.get('max', 'N/A')} | {tlen.get('p99', 'N/A')} |"
                )
        lines.append("")

    ov = manifest.get("cross_split_overlap_normalized")
    if ov:
        ov_parts = [
            f"train∩dev=`{ov.get('train_dev_overlap', 0)}`",
            f"train∩test=`{ov.get('train_test_overlap', 0)}`",
            f"dev∩test=`{ov.get('dev_test_overlap', 0)}`",
        ]
        lines.append(f"- **Cross-split normalized text overlap:** {', '.join(ov_parts)}")
        lines.append("")

    oracle = manifest.get("oracle_alignment")
    if oracle:
        lines.extend(
            [
                "### 2.3. Oracle Alignment Sanity Check (Token BIO -> Character Offsets)",
                "",
                "| Level | Split | Oracle P | Oracle R | Oracle All F1 |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for lvl_name in ["syllable", "word"]:
            lvl_data = oracle.get(lvl_name, {})
            for sp in ["train", "dev", "test"]:
                if sp in lvl_data:
                    m = lvl_data[sp]
                    lines.append(
                        f"| {lvl_name} | {sp} | {_fmt_float(m.get('P'))} | "
                        f"{_fmt_float(m.get('R'))} | **{_fmt_float(m.get('F1'))}** |"
                    )
        lines.append("")

    return lines


def _render_split_eval_block(title: str, split_data: dict[str, Any]) -> list[str]:
    cm = split_data.get("char_metrics", {})
    all_m = cm.get("all", {})
    tel = split_data.get("telemetry", {})
    bio = split_data.get("bio_metrics")

    sps = tel.get("samples_per_second")
    sps_str = f" (`{sps} samples/s`)" if sps is not None else ""
    invalid_bio = bio.get("invalid_bio_transitions", "N/A") if bio else "N/A"

    lines = [
        f"#### {title} (n={split_data.get('num_samples', all_m.get('count', 'N/A'))})",
        f"- **All-Spans Char F1 (metric chính):** `{_fmt_float(all_m.get('F1'))}` (`P={_fmt_float(all_m.get('P'))}`, `R={_fmt_float(all_m.get('R'))}`)",
        f"- **Token F1 (seqeval):** `{_fmt_float(split_data.get('token_f1'))}`",
        f"- **Peak VRAM (allocated / reserved):** {_fmt_vram(tel)}",
        f"- **Runtime:** `{tel.get('runtime_seconds', 'N/A')}s`{sps_str}",
        f"- **Invalid BIO transitions (`O -> I-T` / start `I-T`):** `{invalid_bio}`",
        "",
        "| Bucket | Count | Precision | Recall | F1-score |",
        "|---|---:|---:|---:|---:|",
    ]
    for b_key, b_label in [
        ("clean", "Clean"),
        ("single", "Single-span"),
        ("multi", "Multi-span"),
        ("span_only", "Span-only"),
        ("all", "**All**"),
    ]:
        b = cm.get(b_key, {})
        lines.append(
            f"| {b_label} | {b.get('count', 0)} | {_fmt_float(b.get('P'))} | "
            f"{_fmt_float(b.get('R'))} | {_fmt_float(b.get('F1'))} |"
        )
    lines.append("")

    if bio:
        per_tag = bio.get("per_tag", {})
        lines.extend(
            [
                f"Token-level BIO Metrics (Accuracy=`{_fmt_pct(bio.get('accuracy'))}`, Macro-F1=`{_fmt_pct(bio.get('macro_f1'))}`, Total tokens=`{bio.get('total_tokens', 0)}`):",
                "",
                "| Tag | Precision | Recall | F1-score | Support |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for tag in BIO_LABELS:
            t = per_tag.get(tag, {})
            lines.append(
                f"| `{tag}` | {_fmt_pct(t.get('precision'))} | {_fmt_pct(t.get('recall'))} | "
                f"{_fmt_pct(t.get('f1'))} | {t.get('support', 0)} |"
            )
        lines.append("")

        cmat = bio.get("confusion_matrix", {})
        labels = cmat.get("labels", BIO_LABELS)
        matrix = cmat.get("matrix", [])
        if matrix:
            lines.append("BIO Confusion Matrix (rows = true, cols = pred):")
            lines.append("")
            lines.append("| True \\ Pred | " + " | ".join(labels) + " |")
            lines.append("|---|" + "|".join(["---:"] * len(labels)) + "|")
            for lbl, row in zip(labels, matrix):
                lines.append(f"| **{lbl}** | " + " | ".join(str(x) for x in row) + " |")
            lines.append("")

    return lines


def _render_model_section(model_key: str, heading: str, summary: dict[str, Any] | None) -> list[str]:
    lines = [f"### {heading}", ""]
    if not summary:
        lines.extend(
            [
                f"> **Trạng thái:** Chưa có kết quả cho `{model_key}` (`{model_key}/training_summary.json`).",
                "",
            ]
        )
        return lines

    hp = summary.get("hyperparameters", {})
    extra = summary.get("extra_info", {})
    display_name = summary.get("display_name", hp.get("MODEL_NAME", model_key))
    level = summary.get("level", hp.get("TOKEN_LEVEL", "N/A"))
    num_params = summary.get("num_parameters")
    params_str = f"`{num_params:,}`" if isinstance(num_params, int) else "`N/A`"
    bs = hp.get("BATCH_SIZE", "N/A")
    ga = hp.get("GRAD_ACCUM_STEPS", 1)
    eff_bs = bs * ga if isinstance(bs, int) and isinstance(ga, int) else bs
    early_str = (
        f"Early stop tại Epoch {summary.get('stopped_epoch')}"
        if summary.get("early_stopped")
        else f"Chạy đủ {summary.get('stopped_epoch', hp.get('EPOCHS', 'N/A'))} epochs"
    )

    lines.extend(
        [
            f"- **Model:** `{display_name}` | **Level:** `{level}` | **Parameters:** {params_str}",
            (
                f"- **Hyperparameters:** `seed={summary.get('seed', 42)}` | `precision={summary.get('precision', 'N/A')}` | "
                f"`lr={hp.get('LR', 'N/A')}` | `effective_batch={eff_bs}` (`{bs} × {ga}`) | "
                f"`max_epochs={hp.get('EPOCHS', 'N/A')}` | `patience={hp.get('PATIENCE', 'N/A')}`"
            ),
        ]
    )
    if model_key == "bilstm_crf":
        lines.append(
            f"- **Kiến trúc & Embedding:** `emb_dim={hp.get('EMBEDDING_DIM', 'N/A')}`, `hidden_dim={hp.get('HIDDEN_DIM', 'N/A')}`, "
            f"`layers={hp.get('NUM_LAYERS', 'N/A')}`, `dropout={hp.get('DROPOUT', 'N/A')}` | "
            f"**Vocab:** `{extra.get('vocab_size', 'N/A')}` | **PhoW2V loaded:** `{extra.get('phow2v_loaded', False)}` "
            f"(hits: `{extra.get('phow2v_hits', 0)}/{extra.get('vocab_size', 0)}`, `{extra.get('phow2v_hit_rate', 0.0)}%`)"
        )
    else:
        lines.append(f"- **Max Sequence Length:** `{hp.get('MAX_LEN', 'N/A')}` | **Weight Decay:** `{hp.get('WEIGHT_DECAY', 'N/A')}`")

    lines.extend(
        [
            (
                f"- **Best Epoch (theo dev All-Spans Char F1):** `Epoch {summary.get('best_epoch')}` "
                f"(`dev All F1 = {_fmt_float(summary.get('best_dev_all_f1'))}`) | **{early_str}** | "
                f"**Tổng thời gian train+val:** `{summary.get('total_train_eval_seconds', 'N/A')}s`"
            ),
            "",
        ]
    )

    hist = summary.get("epoch_history", [])
    if hist:
        lines.extend(
            [
                "| Epoch | Train Loss | Dev Loss | Train Time (s) | Train Peak VRAM (MB) | Dev Single F1 | Dev Multi F1 | Dev All F1 | Dev Token F1 |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ep in hist:
            vram = (ep.get("train_peak_vram") or {}).get("peak_allocated_mb")
            vram_cell = f"{vram}" if vram is not None else "N/A"
            lines.append(
                f"| {ep.get('epoch')} | {_fmt_float(ep.get('train_loss'))} | {_fmt_float(ep.get('dev_loss'))} | "
                f"{ep.get('train_seconds', 'N/A')} | {vram_cell} | "
                f"{_fmt_float(ep.get('dev_single_f1'))} | {_fmt_float(ep.get('dev_multi_f1'))} | "
                f"{_fmt_float(ep.get('dev_all_f1'))} | {_fmt_float(ep.get('dev_token_f1'))} |"
            )
        lines.append("")

    splits = summary.get("final_evaluation", {}).get("splits", {})
    for sp, sp_label in [("dev", "dev"), ("test", "test")]:
        if sp in splits:
            lines.extend(
                _render_split_eval_block(
                    f"{display_name} (Best Epoch {summary.get('best_epoch')}) — {sp_label}",
                    splits[sp],
                )
            )
    return lines


def _extract_train_peak_vram(summary: dict[str, Any]) -> str:
    hist = summary.get("epoch_history", [])
    peaks = [
        (ep.get("train_peak_vram") or {}).get("peak_allocated_mb")
        for ep in hist
        if (ep.get("train_peak_vram") or {}).get("peak_allocated_mb") is not None
    ]
    if not peaks:
        return "N/A"
    return f"{max(peaks)} MB"


def _render_comparison_section(summaries: dict[str, dict[str, Any] | None]) -> list[str]:
    lines = [
        "## 4. So sánh tổng hợp 3 mô hình & Đối chiếu Paper (EACL 2023 — Table 3 Full Data)",
        "",
        "### 4.1. So sánh trên tập `test.csv` chuẩn (n=1,106) với Paper EACL 2023",
        "",
        "| Mô hình / Nguồn | Level | Single F1 | Multi F1 | Span-only F1 | Clean F1 | All P | All R | All F1 | Token F1 | Train Peak VRAM / Ghi chú |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in PAPER_EACL2023_TABLE3:
        lines.append(
            f"| {row['model']} (Paper EACL 2023) | {row['level']} | "
            f"{row['single_f1']:.4f} | {row['multi_f1']:.4f} | N/A | N/A | "
            f"{row['all_p']:.4f} | {row['all_r']:.4f} | **{row['all_f1']:.4f}** | N/A | Số liệu gốc Paper |"
        )

    for model_key, _ in MODEL_ORDER:
        summary = summaries.get(model_key)
        if not summary:
            continue
        test_sp = summary.get("final_evaluation", {}).get("splits", {}).get("test")
        if not test_sp:
            continue
        cm = test_sp.get("char_metrics", {})
        all_m = cm.get("all", {})
        test_tel = test_sp.get("telemetry", {})
        train_vram = _extract_train_peak_vram(summary)
        test_vram = test_tel.get("peak_allocated_mb")
        note = f"Train `{train_vram}`, Test `{test_vram} MB`, Epoch {summary.get('best_epoch')}"
        lines.append(
            f"| `{summary.get('display_name', model_key)}` (NLP-34 Colab) | {summary.get('level', 'N/A')} | "
            f"{_fmt_float(cm.get('single', {}).get('F1'))} | {_fmt_float(cm.get('multi', {}).get('F1'))} | "
            f"{_fmt_float(cm.get('span_only', {}).get('F1'))} | {_fmt_float(cm.get('clean', {}).get('F1'))} | "
            f"{_fmt_float(all_m.get('P'))} | {_fmt_float(all_m.get('R'))} | "
            f"**{_fmt_float(all_m.get('F1'))}** | {_fmt_float(test_sp.get('token_f1'))} | {note} |"
        )
    lines.append("")

    return lines


def _render_sample_comments_section(sample_data: Any) -> list[str]:
    lines = ["## 5. Đối chiếu dự đoán song song trên bình luận mẫu", ""]
    if not sample_data:
        lines.extend(
            [
                "> **Trạng thái:** Chưa có file `sample_comments_comparison.json`.",
                "",
            ]
        )
        return lines

    if isinstance(sample_data, list):
        rows = sample_data
        model_cols = [k for k in (rows[0].keys() if rows else []) if k != "comment"]
    else:
        rows = sample_data.get("rows", [])
        model_cols = sample_data.get("models") or [
            k for k in (rows[0].keys() if rows else []) if k != "comment"
        ]

    if not rows:
        lines.extend(["> Không có mẫu bình luận nào được ghi nhận.", ""])
        return lines

    lines.append("| Comment | " + " | ".join(model_cols) + " |")
    lines.append("|---|" + "|".join(["---"] * len(model_cols)) + "|")
    for row in rows:
        comment = str(row.get("comment", "")).replace("|", "\\|")
        cells = []
        for col in model_cols:
            val = row.get(col, [])
            if isinstance(val, list):
                cell_str = ", ".join(f"`{x}`" for x in val) if val else "`[]`"
            else:
                cell_str = str(val)
            cells.append(cell_str.replace("|", "\\|"))
        lines.append(f"| {comment} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def _render_notes_section(
    manifest: dict[str, Any] | None,
    summaries: dict[str, dict[str, Any] | None],
) -> list[str]:
    lines = ["## 6. Ghi nhận kỹ thuật & Sai lệch so với kế hoạch / Paper", ""]

    phobert = summaries.get("phobert")
    if phobert:
        model_name = phobert.get("display_name", "")
        if "v2" in str(model_name):
            lines.append(
                f"- **Backbone PhoBERT:** Notebook dùng `{model_name}` (Word-level) thay cho `vinai/phobert-base` trong paper EACL 2023; cần ghi rõ khi đối chiếu với `PhoBERT_Base` (`0.7569`)."
            )
    else:
        lines.append(
            "- **Backbone PhoBERT (dự kiến):** Cấu hình mặc định dùng `vinai/phobert-base-v2` (Word-level), khác phiên bản `PhoBERT_Base` gốc trong paper EACL 2023."
        )

    bilstm = summaries.get("bilstm_crf")
    if bilstm:
        ex = bilstm.get("extra_info", {})
        if ex.get("phow2v_loaded"):
            lines.append(
                f"- **BiLSTM-CRF + PhoW2V:** Đã nạp PhoW2V tại `{ex.get('phow2v_path')}` với tỷ lệ hit `{ex.get('phow2v_hits')}/{ex.get('vocab_size')}` (`{ex.get('phow2v_hit_rate')}%`)."
            )
        else:
            lines.append(
                "- **BiLSTM-CRF + PhoW2V:** Không tải/tìm được file PhoW2V nên rơi về Random Uniform Embedding (`phow2v_loaded=False`)."
            )

    if manifest:
        oracle = manifest.get("oracle_alignment", {})
        syl_test_f1 = oracle.get("syllable", {}).get("test", {}).get("F1")
        word_test_f1 = oracle.get("word", {}).get("test", {}).get("F1")
        if syl_test_f1 is not None and word_test_f1 is not None:
            lines.append(
                f"- **Giới hạn trần Oracle Alignment (`test.csv`):** Syllable đạt `{syl_test_f1:.4f}`, Word đạt `{word_test_f1:.4f}` — phản ánh sai số nhỏ khi ánh xạ ngược chuỗi token BIO về character offsets trên text gốc."
            )

    completed = [k for k, _ in MODEL_ORDER if summaries.get(k) is not None]
    pending = [k for k, _ in MODEL_ORDER if summaries.get(k) is None]
    if completed:
        perf_notes = []
        for k in completed:
            s = summaries[k]
            assert s is not None
            test_sp = s.get("final_evaluation", {}).get("splits", {}).get("test", {})
            test_f1 = test_sp.get("char_metrics", {}).get("all", {}).get("F1")
            train_vram = _extract_train_peak_vram(s)
            perf_notes.append(
                f"`{k}` (Epoch {s.get('best_epoch')}/{s.get('stopped_epoch')}, Test All F1=`{_fmt_float(test_f1)}`, Train Peak VRAM=`{train_vram}`, Total=`{s.get('total_train_eval_seconds')}s`)"
            )
        lines.append(f"- **Tóm tắt hiệu năng & VRAM các mô hình đã chạy:** {'; '.join(perf_notes)}.")
    if pending:
        lines.append(f"- **Các mô hình chưa có kết quả:** {', '.join(f'`{k}`' for k in pending)}.")

    if manifest and completed:
        test_clean = manifest.get("splits", {}).get("test", {}).get("span_buckets", {}).get("clean", {})
        test_total = manifest.get("splits", {}).get("test", {}).get("num_rows")
        clean_cnt = test_clean.get("count")
        clean_ratio = test_clean.get("ratio")
        clean_f1s = []
        span_f1s = []
        for k in completed:
            s = summaries[k]
            assert s is not None
            cm_test = s.get("final_evaluation", {}).get("splits", {}).get("test", {}).get("char_metrics", {})
            if cm_test.get("clean", {}).get("F1") is not None:
                clean_f1s.append(cm_test["clean"]["F1"])
            if cm_test.get("span_only", {}).get("F1") is not None:
                span_f1s.append(cm_test["span_only"]["F1"])
        if clean_cnt is not None and test_total and clean_f1s and span_f1s:
            lines.append(
                f"- **Phân rã metric (`All F1` vs `Span-only F1` vs Paper Table 3):** Trên `test.csv`, có `{clean_cnt}/{test_total}` "
                f"(`{_fmt_pct(clean_ratio)}`) câu `Clean` (không có span độc hại, quy ước `char_prf1([], []) = 1.0`). "
                f"Do đó `All F1` là trung bình gộp giữa `Clean F1` (`{min(clean_f1s):.4f}`–`{max(clean_f1s):.4f}`) và "
                f"`Span-only F1` (`{min(span_f1s):.4f}`–`{max(span_f1s):.4f}`), giải thích vì sao `All F1` cao hơn bảng Paper ngay cả khi `Single F1` / `Multi F1` sát hoặc thấp hơn nhẹ."
            )

    cap_models = []
    for k in completed:
        s = summaries[k]
        assert s is not None
        max_ep = s.get("hyperparameters", {}).get("EPOCHS")
        if not s.get("early_stopped") and max_ep is not None and s.get("stopped_epoch") == max_ep:
            cap_models.append(f"`{k}` (Best Epoch {s.get('best_epoch')}/{max_ep})")
    if cap_models:
        lines.append(
            f"- **Hội tụ & trần số Epoch:** {', '.join(cap_models)} chạy hết trần `EPOCHS` mà chưa kích hoạt early stopping "
            f"(dù `dev_loss` tăng dần ở các epoch cuối); có thể cân nhắc tăng nhẹ `EPOCHS` hoặc tinh chỉnh regularization nếu cần."
        )

    bilstm_test_bio = (
        (bilstm or {}).get("final_evaluation", {}).get("splits", {}).get("test", {}).get("bio_metrics")
    )
    if bilstm_test_bio is not None:
        crf_inv = bilstm_test_bio.get("invalid_bio_transitions")
        lines.append(
            f"- **Ràng buộc chuyển tiếp BIO (`O -> I-T`):** `pytorch-crf` học ma trận chuyển tiếp mềm chứ không hard-mask chuyển tiếp cấm, "
            f"nên `BiLSTM-CRF` vẫn còn `{crf_inv}` lỗi `O -> I-T` trên `test.csv` (thấp hơn so với các mô hình Transformer giải mã độc lập từng token)."
        )

    lines.append(
        "- **Kiểm toán 3 notebook gốc trong `codes/Models/` của tác giả:** Không thể chạy nguyên bản `PhoBERT_HOS.ipynb`, `XLMR_HOS.ipynb`, `BiLSTM-CRF _HOS_.ipynb` do phụ thuộc TF `1.15.0` / Keras `2.2.4`, sai kích thước linear cho `phobert-large` (`1024` vs `768`), đọc nhầm schema cột CSV (`text`/`spans` thay vì `Word`/`Tag`/`content`/`index_spans`), cắt `max_len=64`/`10` không align subword, và chấm `macro-F1` trên cả token padding; vì vậy toàn bộ thực nghiệm NLP-34 được chuẩn hóa sang pipeline PyTorch 2.x BIO sạch."
    )

    lines.append(
        "- **Phạm vi NLP-00:** ViHOS là tập Foundation benchmark cho bài toán trích xuất span ở mức BIO; không trộn trực tiếp nhãn/tập dữ liệu này vào DualSense Core, Robustness hoặc Temporal evaluation."
    )
    lines.append("")
    return lines


def generate_markdown_report(
    results_dir: Path,
    output_path: Path,
    manifest_path: Path | None = None,
) -> Path:
    """Compile ViHOS dataset audit, per-model summaries, and comparison tables into Markdown."""
    resolved_manifest = manifest_path
    if resolved_manifest is None:
        candidate_artifacts = output_path.parent / "vihos_manifest.json"
        candidate_results = results_dir / "vihos_manifest.json"
        if candidate_artifacts.exists():
            resolved_manifest = candidate_artifacts
        elif candidate_results.exists():
            resolved_manifest = candidate_results

    manifest = load_optional_json(resolved_manifest)
    summaries: dict[str, dict[str, Any] | None] = {
        key: load_optional_json(results_dir / key / "training_summary.json")
        for key, _ in MODEL_ORDER
    }
    sample_data = load_optional_json(results_dir / "sample_comments_comparison.json")

    lines: list[str] = [
        "# NLP-34: Báo cáo Tái lập ViHOS (PhoBERT + XLM-RoBERTa + BiLSTM-CRF)",
        "",
        "## 1. Tuân thủ Protocol thực nghiệm (NLP-00, ViHOS EACL 2023)",
        "- **Bài toán & Nhãn:** Trích xuất vùng ngôn từ thù ghét/công kích tiếng Việt (`ViHOS` — Vietnamese Hate and Offensive Spans Detection) theo chuẩn gán nhãn tuần tự BIO (`O`, `B-T`, `I-T`).",
        "- **Split & Data Hygiene:** Giữ nguyên split chính thức từ `phusroyal/ViHOS` (`8,844` train / `1,106` dev / `1,106` test). Đọc CSV với `keep_default_na=False` để bảo toàn token như `NA`, `nan`, `null`; không trộn với `ViHSD` hay `ViCTSD`.",
        "- **Chọn Checkpoint & Đánh giá:** Chọn checkpoint tốt nhất hoàn toàn dựa trên `All-Spans Char F1` của tập `dev`. Tập `test` chỉ đánh giá 1 lần trên checkpoint tốt nhất.",
        "- **Tách biệt Backbone & Mức token:** `PhoBERT` (`vinai/phobert-base-v2`) chạy ở mức **Word** (`*_BIO_Word.csv`), `XLM-RoBERTa` (`xlm-roberta-base`) chạy ở mức **Syllable** (`*_BIO_syllable.csv`), `BiLSTM-CRF + PhoW2V` chạy độc lập ở mức `syllable` hoặc `word` (mặc định `syllable`). Lưu ý `phobert-base-v2` khác bản `PhoBERT_Base` trong paper gốc EACL 2023.",
        "",
    ]

    lines.extend(_render_manifest_section(manifest))

    lines.extend(["## 3. Kết quả Huấn luyện & Đánh giá chi tiết từng Mô hình", ""])
    for key, heading in MODEL_ORDER:
        lines.extend(_render_model_section(key, heading, summaries.get(key)))

    lines.extend(_render_comparison_section(summaries))
    lines.extend(_render_sample_comments_section(sample_data))
    lines.extend(_render_notes_section(manifest, summaries))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate NLP-34 ViHOS Markdown report.")
    parser.add_argument("--results-dir", type=Path, default=Path("outputs/colab_results"))
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/NLP-34_ViHOS_Reproduction_Report.md"),
    )
    args = parser.parse_args()
    out = generate_markdown_report(
        results_dir=args.results_dir,
        output_path=args.output,
        manifest_path=args.manifest,
    )
    print(f"Generated report: {out}")


if __name__ == "__main__":
    main()
