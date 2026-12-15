"""
Inference Smoke Test for ViSoBERT (uitnlp/visobert)
===================================================
Checks public Hugging Face checkpoint availability, tokenizer compatibility
(comparing default transformers v5 AutoTokenizer vs native SentencePiece BPE),
native MLM inference (AutoModelForMaskedLM), and base encoder feature extraction
(AutoModel) on a small Vietnamese social media batch.

Scope: INFERENCE-ONLY smoke test (no weight updates, no fine-tuning, no
pretraining reproduction).
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

# Ensure UTF-8 output on Windows consoles (Vietnamese text + emojis)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


DEFAULT_MODEL_ID = "uitnlp/visobert"
DEFAULT_REVISION = "80164d176be1df83c1c6ded102ae222efa10d6fb"


class NativeViSoBERTTokenizer:
    """
    Exact Fairseq/XLM-R SentencePiece BPE tokenizer matching transformers v4.20.0
    (src/transformers/models/xlm_roberta/tokenization_xlm_roberta.py).

    Needed under transformers>=5 where AutoTokenizer/XLMRobertaTokenizer forces
    a Rust tokenizers.models.Unigram backend even though uitnlp/visobert's
    sentencepiece.bpe.model has TrainerSpec.model_type = 2 (BPE).
    """

    bos_token = "<s>"
    pad_token = "<pad>"
    eos_token = "</s>"
    cls_token = "<s>"
    sep_token = "</s>"
    unk_token = "<unk>"
    mask_token = "<mask>"

    bos_token_id = 0
    pad_token_id = 1
    eos_token_id = 2
    cls_token_id = 0
    sep_token_id = 2
    unk_token_id = 3

    def __init__(self, spm_model_path: str):
        import sentencepiece as spm

        self.spm_model_path = spm_model_path
        self.sp = spm.SentencePieceProcessor(model_file=spm_model_path)
        self.fairseq_offset = 1
        self.mask_token_id = len(self.sp) + self.fairseq_offset  # 15001
        self.vocab_size = len(self.sp) + self.fairseq_offset + 1  # 15002
        self._special_to_id = {
            self.bos_token: 0,
            self.pad_token: 1,
            self.eos_token: 2,
            self.unk_token: 3,
            self.mask_token: self.mask_token_id,
        }
        self._id_to_special = {v: k for k, v in self._special_to_id.items()}

    def tokenize(self, text: str) -> list[str]:
        if self.mask_token not in text:
            return self.sp.encode(text, out_type=str)
        parts = text.split(self.mask_token)
        tokens: list[str] = []
        for idx, part in enumerate(parts):
            stripped = part.strip()
            if stripped:
                tokens.extend(self.sp.encode(stripped, out_type=str))
            if idx < len(parts) - 1:
                tokens.append(self.mask_token)
        return tokens

    def convert_token_to_id(self, token: str) -> int:
        if token in self._special_to_id:
            return self._special_to_id[token]
        spm_id = self.sp.piece_to_id(token)
        return spm_id + self.fairseq_offset if spm_id != 0 else self.unk_token_id

    def convert_id_to_token(self, idx: int) -> str:
        if idx in self._id_to_special:
            return self._id_to_special[idx]
        spm_id = idx - self.fairseq_offset
        if 0 <= spm_id < len(self.sp):
            return self.sp.id_to_piece(spm_id)
        return f"<unused_{idx}>"

    def encode_single(self, text: str, max_length: int = 128) -> tuple[list[str], list[int]]:
        pieces = self.tokenize(text)
        max_content = max_length - 2
        if len(pieces) > max_content:
            pieces = pieces[:max_content]
        ids = [self.bos_token_id] + [self.convert_token_to_id(p) for p in pieces] + [self.eos_token_id]
        return pieces, ids

    def encode_batch(self, texts: list[str], max_length: int = 128):
        import torch

        all_pieces = []
        all_ids = []
        for t in texts:
            pieces, ids = self.encode_single(t, max_length=max_length)
            all_pieces.append(pieces)
            all_ids.append(ids)
        max_len = max(len(x) for x in all_ids)
        padded_ids = [x + [self.pad_token_id] * (max_len - len(x)) for x in all_ids]
        attn_mask = [[1] * len(x) + [0] * (max_len - len(x)) for x in all_ids]
        return (
            {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            },
            all_pieces,
            all_ids,
        )


def get_env_info() -> dict:
    import torch
    import transformers

    info = {
        "python": sys.version.split()[0],
        "python_full": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "transformers": transformers.__version__,
    }
    pkg_map = {
        "tokenizers": "tokenizers",
        "sentencepiece": "sentencepiece",
        "huggingface_hub": "huggingface_hub",
        "numpy": "numpy",
        "protobuf": "google.protobuf",
        "safetensors": "safetensors",
    }
    for label, mod_name in pkg_map.items():
        try:
            mod = __import__(mod_name, fromlist=["__version__"])
            info[label] = getattr(mod, "__version__", "installed (no __version__)")
        except Exception:
            info[label] = "not installed"
    return info


def run_smoke_test(
    model_id: str,
    revision: str,
    max_length: int,
    device_str: str,
    save_json: str | None = None,
) -> dict:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoModel, AutoModelForMaskedLM, AutoTokenizer

    total_t0 = time.perf_counter()
    device = torch.device(device_str)
    results: dict = {
        "mode": "inference-only smoke test",
        "model_id": model_id,
        "revision": revision,
        "max_length": max_length,
        "device": str(device),
        "environment": get_env_info(),
        "status": "running",
        "warnings_and_findings": [],
    }

    print("=" * 76)
    print("ViSoBERT Inference Smoke Test (Inference-Only)")
    print("=" * 76)
    print(f"Model ID  : {model_id}")
    print(f"Revision  : {revision}")
    print(f"Device    : {device}")
    print(f"Max Len   : {max_length}")
    print("Environment:", json.dumps(results["environment"], ensure_ascii=False, indent=2))

    # 1. Load Config
    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    t_config = time.perf_counter() - t0
    results["config"] = {
        "load_time_s": round(t_config, 4),
        "model_type": getattr(config, "model_type", None),
        "architectures": getattr(config, "architectures", None),
        "vocab_size": getattr(config, "vocab_size", None),
        "hidden_size": getattr(config, "hidden_size", None),
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "num_attention_heads": getattr(config, "num_attention_heads", None),
        "intermediate_size": getattr(config, "intermediate_size", None),
        "max_position_embeddings": getattr(config, "max_position_embeddings", None),
        "layer_norm_eps": getattr(config, "layer_norm_eps", None),
        "type_vocab_size": getattr(config, "type_vocab_size", None),
        "hidden_dropout_prob": getattr(config, "hidden_dropout_prob", None),
        "attention_probs_dropout_prob": getattr(config, "attention_probs_dropout_prob", None),
        "bos_token_id": getattr(config, "bos_token_id", None),
        "pad_token_id": getattr(config, "pad_token_id", None),
        "eos_token_id": getattr(config, "eos_token_id", None),
        "transformers_version_saved": getattr(config, "transformers_version", None),
    }
    print(f"\n[1/5] Config loaded in {t_config:.3f}s:")
    print(json.dumps(results["config"], ensure_ascii=False, indent=2))

    # 2. Inspect HF AutoTokenizer vs Native SentencePiece BPE
    t0 = time.perf_counter()
    hf_tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    t_hf_tok = time.perf_counter() - t0
    hf_backend = (
        type(hf_tokenizer._tokenizer.model).__name__
        if hasattr(hf_tokenizer, "_tokenizer")
        else "SentencePieceSlow"
    )

    t0 = time.perf_counter()
    spm_path = hf_hub_download(model_id, "sentencepiece.bpe.model", revision=revision)
    native_tokenizer = NativeViSoBERTTokenizer(spm_path)
    t_native_tok = time.perf_counter() - t0

    results["tokenizer_check"] = {
        "hf_autotokenizer": {
            "load_time_s": round(t_hf_tok, 4),
            "class": hf_tokenizer.__class__.__name__,
            "is_fast": bool(getattr(hf_tokenizer, "is_fast", False)),
            "backend_model": hf_backend,
            "vocab_size": hf_tokenizer.vocab_size,
            "model_max_length": hf_tokenizer.model_max_length,
            "special_tokens": {
                "bos_token": [hf_tokenizer.bos_token, hf_tokenizer.bos_token_id],
                "pad_token": [hf_tokenizer.pad_token, hf_tokenizer.pad_token_id],
                "eos_token": [hf_tokenizer.eos_token, hf_tokenizer.eos_token_id],
                "unk_token": [hf_tokenizer.unk_token, hf_tokenizer.unk_token_id],
                "mask_token": [hf_tokenizer.mask_token, hf_tokenizer.mask_token_id],
            },
        },
        "native_spm_bpe": {
            "load_time_s": round(t_native_tok, 4),
            "spm_pieces": len(native_tokenizer.sp),
            "fairseq_vocab_size": native_tokenizer.vocab_size,
            "mask_token_id": native_tokenizer.mask_token_id,
        },
    }

    if hf_tokenizer.model_max_length > 10000:
        results["warnings_and_findings"].append(
            f"Missing tokenizer_config.json: AutoTokenizer.model_max_length={hf_tokenizer.model_max_length} "
            "(must pass explicit max_length<=512, or 128 per paper)."
        )
    if hf_backend == "Unigram":
        results["warnings_and_findings"].append(
            f"CRITICAL COMPATIBILITY ISSUE in transformers {results['environment']['transformers']}: "
            "AutoTokenizer converts sentencepiece.bpe.model (TrainerSpec.model_type=2, BPE) into "
            "tokenizers.models.Unigram (even with use_fast=False), shattering Vietnamese words and "
            "severely degrading MLM logits. Use Native SentencePiece BPE or pin transformers<5 (use_fast=False)."
        )

    print(f"\n[2/5] Tokenizer check (HF AutoTokenizer: {t_hf_tok:.3f}s | Native SPM BPE: {t_native_tok:.3f}s):")
    print(f"  HF AutoTokenizer : class={hf_tokenizer.__class__.__name__}, is_fast={hf_tokenizer.is_fast}, "
          f"backend={hf_backend}, vocab_size={hf_tokenizer.vocab_size}, model_max_length={hf_tokenizer.model_max_length}")
    print(f"  Native SPM BPE   : spm_pieces={len(native_tokenizer.sp)}, fairseq_vocab_size={native_tokenizer.vocab_size}, "
          f"mask_token_id={native_tokenizer.mask_token_id}")

    # Small Vietnamese social media batch (raw text, no word segmentation)
    sample_batch = [
        "hào quang rực rỡ",
        "e cảmơn anh 😍😍",
        "d4y l4 vj du cko mot cau teencode",
        "cai con do choi do mua o dau nhi 😂😂",
    ]

    t0 = time.perf_counter()
    native_enc, native_pieces, native_ids = native_tokenizer.encode_batch(sample_batch, max_length=max_length)
    t_encode = time.perf_counter() - t0

    token_comparison = []
    for text, sp_p, sp_id in zip(sample_batch, native_pieces, native_ids):
        hf_p = hf_tokenizer.tokenize(text)
        hf_id = hf_tokenizer.encode(text, truncation=True, max_length=max_length)
        token_comparison.append(
            {
                "text": text,
                "native_spm_bpe_tokens": sp_p,
                "native_spm_bpe_len": len(sp_id),
                "hf_autotokenizer_tokens": hf_p,
                "hf_autotokenizer_len": len(hf_id),
                "exact_match": sp_p == hf_p and sp_id == hf_id,
            }
        )
    results["tokenization_comparison"] = {
        "batch_size": len(sample_batch),
        "native_encode_time_s": round(t_encode, 5),
        "native_input_ids_shape": list(native_enc["input_ids"].shape),
        "samples": token_comparison,
    }
    print(f"\n[3/5] Batch tokenization comparison ({len(sample_batch)} samples, native encode {t_encode*1000:.2f}ms):")
    for row in token_comparison:
        print(f"  Text         : {row['text']}  [match={row['exact_match']}]")
        print(f"    Native BPE : {row['native_spm_bpe_tokens']} (len={row['native_spm_bpe_len']})")
        print(f"    HF5 Unigram: {row['hf_autotokenizer_tokens']} (len={row['hf_autotokenizer_len']})")

    # 4. AutoModelForMaskedLM inference (Native SPM BPE vs HF5 AutoTokenizer)
    t0 = time.perf_counter()
    mlm_model = AutoModelForMaskedLM.from_pretrained(model_id, revision=revision)
    mlm_model.to(device)
    mlm_model.eval()
    t_mlm_load = time.perf_counter() - t0
    mlm_total_params = sum(p.numel() for p in mlm_model.parameters())

    masked_batch = [
        "hào quang rực <mask>",
        "sản phẩm này dùng rất <mask> luôn 😍",
        "hom nay troi dep qua <mask> oi",
    ]

    # 4a. Native SPM BPE forward
    m_native_enc, _, _ = native_tokenizer.encode_batch(masked_batch, max_length=max_length)
    m_native_enc = {k: v.to(device) for k, v in m_native_enc.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        mlm_out_native = mlm_model(**m_native_enc)
    t_mlm_fwd_native = time.perf_counter() - t0

    logits_native = mlm_out_native.logits
    native_preds = []
    for i, text in enumerate(masked_batch):
        pos = (m_native_enc["input_ids"][i] == native_tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()
        probs = torch.softmax(logits_native[i, pos], dim=-1)
        tp, ti = torch.topk(probs, k=5)
        native_preds.append(
            {
                "input": text,
                "mask_index": pos,
                "top5": [
                    {"token": native_tokenizer.convert_id_to_token(tid), "id": int(tid), "prob": round(float(p), 4)}
                    for tid, p in zip(ti.tolist(), tp.tolist())
                ],
            }
        )

    # 4b. HF5 default AutoTokenizer forward (to document silent degradation)
    m_hf_enc = hf_tokenizer(
        masked_batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        mlm_out_hf = mlm_model(**m_hf_enc)
    t_mlm_fwd_hf = time.perf_counter() - t0

    logits_hf = mlm_out_hf.logits
    hf_preds = []
    for i, text in enumerate(masked_batch):
        pos = (m_hf_enc["input_ids"][i] == hf_tokenizer.mask_token_id).nonzero(as_tuple=True)[0].item()
        probs = torch.softmax(logits_hf[i, pos], dim=-1)
        tp, ti = torch.topk(probs, k=5)
        hf_preds.append(
            {
                "input": text,
                "mask_index": pos,
                "top5": [
                    {"token": hf_tokenizer.convert_ids_to_tokens(tid), "id": int(tid), "prob": round(float(p), 4)}
                    for tid, p in zip(ti.tolist(), tp.tolist())
                ],
            }
        )

    results["mlm_inference"] = {
        "model_class": mlm_model.__class__.__name__,
        "load_time_s": round(t_mlm_load, 4),
        "total_parameters": mlm_total_params,
        "native_spm_bpe": {
            "forward_time_s": round(t_mlm_fwd_native, 4),
            "logits_shape": list(logits_native.shape),
            "logits_dtype": str(logits_native.dtype),
            "has_nan": bool(torch.isnan(logits_native).any().item()),
            "has_inf": bool(torch.isinf(logits_native).any().item()),
            "predictions": native_preds,
        },
        "hf5_unigram_comparison": {
            "forward_time_s": round(t_mlm_fwd_hf, 4),
            "logits_shape": list(logits_hf.shape),
            "predictions": hf_preds,
        },
    }
    print(f"\n[4/5] AutoModelForMaskedLM ({mlm_model.__class__.__name__}, {mlm_total_params:,} params) "
          f"loaded in {t_mlm_load:.3f}s:")
    print(f"  Native SPM BPE forward: {t_mlm_fwd_native*1000:.2f}ms | logits={list(logits_native.shape)} | "
          f"NaN={results['mlm_inference']['native_spm_bpe']['has_nan']} | Inf={results['mlm_inference']['native_spm_bpe']['has_inf']}")
    for npred, hpred in zip(native_preds, hf_preds):
        n_str = ", ".join(f"{x['token']} ({x['prob']:.4f})" for x in npred["top5"][:3])
        h_str = ", ".join(f"{x['token']} ({x['prob']:.4f})" for x in hpred["top5"][:3])
        print(f"  Prompt       : {npred['input']}")
        print(f"    Native BPE : {n_str}")
        print(f"    HF5 Unigram: {h_str}")

    del mlm_model, mlm_out_native, mlm_out_hf, logits_native, logits_hf

    # 5. AutoModel base encoder feature extraction (using verified Native SPM BPE batch)
    t0 = time.perf_counter()
    enc_model = AutoModel.from_pretrained(model_id, revision=revision)
    enc_model.to(device)
    enc_model.eval()
    t_enc_load = time.perf_counter() - t0
    enc_total_params = sum(p.numel() for p in enc_model.parameters())

    enc_inputs = {k: v.to(device) for k, v in native_enc.items()}
    t0 = time.perf_counter()
    with torch.no_grad():
        enc_out = enc_model(**enc_inputs)
    t_enc_fwd = time.perf_counter() - t0

    last_hidden = enc_out.last_hidden_state
    pooler = getattr(enc_out, "pooler_output", None)
    cls_norms = torch.linalg.norm(last_hidden[:, 0, :], dim=-1).tolist()

    results["encoder_inference"] = {
        "model_class": enc_model.__class__.__name__,
        "load_time_s": round(t_enc_load, 4),
        "forward_time_s": round(t_enc_fwd, 4),
        "batch_size": len(sample_batch),
        "total_parameters": enc_total_params,
        "last_hidden_state_shape": list(last_hidden.shape),
        "last_hidden_state_dtype": str(last_hidden.dtype),
        "pooler_output_shape": list(pooler.shape) if pooler is not None else None,
        "has_nan": bool(torch.isnan(last_hidden).any().item()),
        "has_inf": bool(torch.isinf(last_hidden).any().item()),
        "mean": round(float(last_hidden.mean().item()), 6),
        "std": round(float(last_hidden.std().item()), 6),
        "min": round(float(last_hidden.min().item()), 6),
        "max": round(float(last_hidden.max().item()), 6),
        "cls_l2_norms": [round(x, 4) for x in cls_norms],
    }
    print(f"\n[5/5] AutoModel ({enc_model.__class__.__name__}, {enc_total_params:,} params) "
          f"loaded in {t_enc_load:.3f}s, forward in {t_enc_fwd*1000:.2f}ms:")
    print(f"  last_hidden_state={list(last_hidden.shape)} | pooler_output={results['encoder_inference']['pooler_output_shape']}")
    print(f"  Stats: mean={results['encoder_inference']['mean']}, std={results['encoder_inference']['std']}, "
          f"min={results['encoder_inference']['min']}, max={results['encoder_inference']['max']}, "
          f"NaN={results['encoder_inference']['has_nan']}, Inf={results['encoder_inference']['has_inf']}")
    print(f"  <s> (CLS) L2 norms: {results['encoder_inference']['cls_l2_norms']}")

    results["total_runtime_s"] = round(time.perf_counter() - total_t0, 4)
    results["status"] = "success_with_compatibility_findings"

    print("\n" + "=" * 76)
    print(f"SMOKE TEST COMPLETED in {results['total_runtime_s']:.3f}s (inference-only)")
    for w in results["warnings_and_findings"]:
        print(f"[FINDING] {w}")
    print("=" * 76)

    if save_json:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {out_path.resolve()}")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="ViSoBERT (uitnlp/visobert) Inference Smoke Test")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--save_json", type=str, default="smoke_test_results.json")
    args = parser.parse_args()

    try:
        run_smoke_test(
            model_id=args.model_id,
            revision=args.revision,
            max_length=args.max_length,
            device_str=args.device,
            save_json=args.save_json,
        )
        return 0
    except Exception as exc:
        print("\n[ERROR] Smoke test failed:", repr(exc), file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
