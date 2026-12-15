"""Synthetic unit and integration tests for the ViSoBERT ViHSD adapter.

No real ViHSD comments or benchmark claims are produced by these tests.
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from src.visobert.metrics_ext import (
    build_paper_comparison,
    compute_in_memory_metrics,
    evaluate_predictions_with_vitoxic,
)
from src.visobert.tokenizer import (
    ARCHITECTURAL_MAX_LENGTH,
    NativeViSoBERTTokenizer,
)
from src.visobert.vihsd_data import (
    audit_vihsd_dataset,
    extract_vihsd_from_zip,
    filter_train_empty_examples,
    load_vihsd_split,
    write_reference_csv,
)
from vitoxic_robust.cli import main as vitoxic_cli_main


def _write_vihsd_csv(path: Path, rows: list[tuple[str, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["free_text", "label_id"])
        for text, label_id in rows:
            writer.writerow([text, label_id])


class _FakeSPM:
    """Deterministic whitespace piece encoder for offline synthetic tests."""

    def __init__(self, vocab: list[str]) -> None:
        # 0:<unk>, 1:<s>, 2:</s>, 3..N: pieces
        self._pieces = ["<unk>", "<s>", "</s>"] + vocab
        self._to_id = {p: i for i, p in enumerate(self._pieces)}

    def __len__(self) -> int:
        return len(self._pieces)

    def encode(self, text: str, out_type=str) -> list[str]:
        return [f"▁{tok}" for tok in text.split()]

    def piece_to_id(self, piece: str) -> int:
        return self._to_id.get(piece, 0)

    def id_to_piece(self, idx: int) -> str:
        return self._pieces[idx]


class _FakeNativeTokenizer(NativeViSoBERTTokenizer):
    """Lightweight offline tokenizer matching NativeViSoBERTTokenizer's exact interface."""

    def __init__(self, spm_dummy_path: Path) -> None:
        self.spm_model_path = spm_dummy_path
        self.spm_sha256 = "0" * 64
        self.model_id = "synthetic/visobert"
        self.revision = "synthetic"
        self.spm_proto_info = {
            "model_type_id": 2,
            "model_type_name": "BPE",
            "normalizer_name": "nmt_nfkc",
            "byte_fallback": False,
        }
        vocab = [
            "▁xin",
            "▁chào",
            "▁bình",
            "▁luận",
            "▁xấu",
            "▁tốt",
            "▁kỳ",
            "▁thị",
            "▁vui",
            "▁buồn",
        ]
        self.sp = _FakeSPM(vocab)
        self.fairseq_offset = 1
        self.mask_token_id = len(self.sp) + self.fairseq_offset
        self.vocab_size = len(self.sp) + self.fairseq_offset + 1
        self.model_max_length = ARCHITECTURAL_MAX_LENGTH
        self._special_to_id = {
            self.bos_token: self.bos_token_id,
            self.pad_token: self.pad_token_id,
            self.eos_token: self.eos_token_id,
            self.unk_token: self.unk_token_id,
            self.mask_token: self.mask_token_id,
        }
        self._id_to_special = {v: k for k, v in self._special_to_id.items()}


class ViSoBERTAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_nested_zip_extraction_and_audit_manifest(self) -> None:
        inner_buf = io.BytesIO()
        with zipfile.ZipFile(inner_buf, "w") as inner_zf:
            inner_zf.writestr("vihsd/train.csv", "free_text,label_id\nxin chào,0\n,0\nbình luận xấu,1\nkỳ thị,2\nxin chào,0\n")
            inner_zf.writestr("__MACOSX/vihsd/._train.csv", b"\x00\x05macjunk")
            inner_zf.writestr("vihsd/dev.csv", "free_text,label_id\nxin chào,0\nbình luận xấu,1\nkỳ thị,2\n")
            inner_zf.writestr("vihsd/test.csv", "free_text,label_id\nvui tốt,0\nbình luận xấu,2\nkỳ thị,2\n")

        outer_zip = self.root / "vihsd-main.zip"
        with zipfile.ZipFile(outer_zip, "w") as outer_zf:
            outer_zf.writestr("vihsd-main/data/vihsd.zip", inner_buf.getvalue())

        data_dir = self.root / "data" / "vihsd"
        source_info = extract_vihsd_from_zip(outer_zip, data_dir)
        self.assertEqual(source_info["source_type"], "local_zip_archive")

        dummy_spm = self.root / "sentencepiece.bpe.model"
        dummy_spm.write_bytes(b"dummy")
        tok = _FakeNativeTokenizer(dummy_spm)

        manifest_path = self.root / "data" / "data_manifest.json"
        audit_path = data_dir / "audit_report.json"
        report = audit_vihsd_dataset(
            data_dir,
            manifest_output=manifest_path,
            audit_output=audit_path,
            tokenizer=tok,
            source_info=source_info,
        )

        self.assertEqual(report["splits"]["train"]["rows"], 5)
        self.assertEqual(report["splits"]["train"]["empty_or_whitespace_text_count"], 1)
        self.assertEqual(report["splits"]["train"]["within_split_exact_duplicate_rows"], 1)
        # Cross-split exact overlap: 'bình luận xấu' appears in train (1) and test (2) -> label conflict!
        self.assertEqual(report["cross_split_leakage"]["train_vs_test"]["exact_label_conflicts"], 1)
        # Token length audit strictly excludes test split
        self.assertIn("train", report["token_length_audit_train_dev_only"])
        self.assertIn("dev", report["token_length_audit_train_dev_only"])
        self.assertNotIn("test", report["token_length_audit_train_dev_only"])

        # Governance flags remain honest (false by default)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertFalse(manifest["license_and_terms_reviewed"])
        self.assertFalse(manifest["access_approved"])
        self.assertTrue((data_dir / "reference_dev.csv").is_file())
        self.assertTrue((data_dir / "reference_test.csv").is_file())

    def test_empty_text_policy_train_only(self) -> None:
        csv_path = self.root / "train.csv"
        _write_vihsd_csv(csv_path, [("xin chào", 0), ("", 0), ("   ", 1), ("kỳ thị", 2)])
        examples = load_vihsd_split(csv_path, "train")

        kept_all, dropped_all = filter_train_empty_examples(examples, "keep_empty")
        self.assertEqual((len(kept_all), dropped_all), (4, 0))

        kept_nonempty, dropped_nonempty = filter_train_empty_examples(examples, "drop_train_only")
        self.assertEqual((len(kept_nonempty), dropped_nonempty), (2, 2))

    def test_tokenizer_max_length_guard_and_empty_text(self) -> None:
        dummy_spm = self.root / "sentencepiece.bpe.model"
        dummy_spm.write_bytes(b"dummy")
        tok = _FakeNativeTokenizer(dummy_spm)

        empty_enc = tok.encode_single("", max_length=16)
        self.assertEqual(empty_enc.input_ids, [0, 2])
        self.assertFalse(empty_enc.truncated)

        long_enc = tok.encode_single("xin chào bình luận tốt vui", max_length=5)
        self.assertEqual(len(long_enc.input_ids), 5)
        self.assertTrue(long_enc.truncated)
        self.assertEqual(long_enc.input_ids[0], 0)
        self.assertEqual(long_enc.input_ids[-1], 2)

        with self.assertRaises(ValueError):
            tok.encode_single("xin chào", max_length=ARCHITECTURAL_MAX_LENGTH + 1)

    def test_weighted_f1_and_vitoxic_evaluator_bridge(self) -> None:
        examples_csv = self.root / "test.csv"
        _write_vihsd_csv(
            examples_csv,
            [("a", 0), ("b", 0), ("c", 1), ("d", 2)],
        )
        examples = load_vihsd_split(examples_csv, "test")
        ref_csv = write_reference_csv(examples, self.root / "reference_test.csv")

        pred_csv = self.root / "predictions_test.csv"
        with pred_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                ["example_id", "gold_label", "predicted_label", "model_name", "split", "seed"]
            )
            preds = ["CLEAN", "CLEAN", "HATE", "HATE"]
            for ex, pred in zip(examples, preds):
                writer.writerow([ex.example_id, ex.gold_label, pred, "visobert", "test", "42"])

        ext = evaluate_predictions_with_vitoxic(pred_csv, ref_csv, self.root / "eval_out")
        in_mem = compute_in_memory_metrics([0, 0, 1, 2], [0, 0, 2, 2])

        self.assertAlmostEqual(ext["macro_f1"], in_mem["macro_f1"])
        self.assertAlmostEqual(ext["weighted_f1"], in_mem["weighted_f1"])
        self.assertAlmostEqual(ext["accuracy"], 0.75)
        # CLEAN: F1=1.0 (sup=2), OFFENSIVE: F1=0.0 (sup=1), HATE: F1=2/3 (sup=1) -> WF1=(2 + 0 + 2/3)/4 = 2/3
        self.assertAlmostEqual(ext["weighted_f1"], 2.0 / 3.0)

        # Also check strict core CLI succeeds with exit code 0 on the same CSV
        cli_out = self.root / "cli_out"
        rc = vitoxic_cli_main(
            [
                "evaluate",
                "--predictions",
                str(pred_csv),
                "--reference",
                str(ref_csv),
                "--output",
                str(cli_out),
            ]
        )
        self.assertEqual(rc, 0)

        # Smoke-test comparison must NOT report benchmark deltas against literature
        smoke_cmp = build_paper_comparison(ext, is_smoke_test=True)
        self.assertEqual(smoke_cmp["result_type"], "SMOKE_TEST_NOT_BENCHMARK")
        self.assertIsNone(smoke_cmp["delta_vs_literature_percentage_points"])

        full_cmp = build_paper_comparison(ext, is_smoke_test=False)
        self.assertEqual(full_cmp["result_type"], "GROUP_RESULT")
        self.assertIsNotNone(full_cmp["delta_vs_literature_percentage_points"])

    def test_end_to_end_synthetic_training_save_reload_and_eval(self) -> None:
        try:
            import torch  # noqa: F401
            from transformers import XLMRobertaConfig, XLMRobertaForSequenceClassification
        except ImportError:
            self.skipTest("torch/transformers not installed")

        # Require real cached sentencepiece model ONLY if present; otherwise create a tiny SPM model
        try:
            import sentencepiece as spm
        except ImportError:
            self.skipTest("sentencepiece not installed")

        corpus_txt = self.root / "tiny_corpus.txt"
        corpus_txt.write_text(
            "xin chào bình luận tốt\nbình luận xấu quá\nkỳ thị vùng miền\nvui buồn cảm ơn 😍\n" * 8,
            encoding="utf-8",
        )
        spm_prefix = self.root / "tiny_bpe"
        spm.SentencePieceTrainer.train(
            input=str(corpus_txt),
            model_prefix=str(spm_prefix),
            vocab_size=40,
            model_type="bpe",
            character_coverage=1.0,
        )
        spm_model_path = self.root / "tiny_bpe.model"
        tok = NativeViSoBERTTokenizer(spm_model_path, verify_bpe=True)

        # Build a tiny local XLMRobertaForSequenceClassification checkpoint
        tiny_ckpt = self.root / "tiny_visobert_ckpt"
        cfg = XLMRobertaConfig(
            vocab_size=tok.vocab_size + 2,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            max_position_embeddings=66,
            pad_token_id=1,
            bos_token_id=0,
            eos_token_id=2,
            num_labels=3,
        )
        tiny_model = XLMRobertaForSequenceClassification(cfg)
        tiny_model.save_pretrained(tiny_ckpt)
        tok.save_pretrained(tiny_ckpt)

        # Create synthetic ViHSD splits
        data_dir = self.root / "synth_vihsd"
        _write_vihsd_csv(
            data_dir / "train.csv",
            [
                ("xin chào bình luận tốt", 0),
                ("vui buồn cảm ơn 😍", 0),
                ("bình luận xấu quá", 1),
                ("xấu quá bình luận", 1),
                ("kỳ thị vùng miền", 2),
                ("kỳ thị xấu quá", 2),
            ],
        )
        _write_vihsd_csv(
            data_dir / "dev.csv",
            [("xin chào tốt", 0), ("xấu quá", 1), ("kỳ thị", 2)],
        )
        _write_vihsd_csv(
            data_dir / "test.csv",
            [("cảm ơn 😍", 0), ("bình luận xấu", 1), ("kỳ thị vùng miền", 2)],
        )

        from src.visobert.train import (
            ViSoBERTTrainConfig,
            predict_from_checkpoint,
            train_and_evaluate,
        )

        run_dir = self.root / "run_out"
        train_cfg = ViSoBERTTrainConfig(
            checkpoint=str(tiny_ckpt),
            checkpoint_revision=None,
            local_files_only=True,
            data_dir=str(data_dir),
            max_length=32,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            gradient_accumulation_steps=2,
            num_train_epochs=2,
            learning_rate=1e-3,
            device="cpu",
            smoke_test=True,
            max_train_samples=6,
            max_dev_samples=3,
            max_test_samples=3,
            log_every_steps=1,
        )
        summary = train_and_evaluate(train_cfg, run_dir)
        self.assertEqual(summary["result_type"], "SMOKE_TEST_NOT_BENCHMARK")
        self.assertTrue((run_dir / "best_model" / "sentencepiece.bpe.model").is_file())
        self.assertTrue((run_dir / "predictions_test.csv").is_file())
        self.assertTrue((run_dir / "eval_test" / "metrics.json").is_file())
        self.assertTrue((run_dir / "run_manifest.json").is_file())

        # Standalone predict from saved best_model/
        pred_out = predict_from_checkpoint(
            run_dir / "best_model",
            data_dir / "test.csv",
            "test",
            self.root / "standalone_pred",
            reference_csv=run_dir / "smoke_reference_test.csv",
            max_length=32,
            batch_size=2,
            device_spec="cpu",
        )
        self.assertEqual(pred_out["official_evaluation"]["support"], 3)


if __name__ == "__main__":
    unittest.main()
