"""Unit tests for NLP-34 incremental and full Markdown report generation."""

import tempfile
import unittest
from pathlib import Path

from src.common import save_json
from src.generate_report import generate_markdown_report


def _sample_manifest() -> dict:
    def _lvl():
        return {
            "token_length": {"min": 1, "mean": 12.0, "p50": 10, "p95": 30, "p99": 50, "max": 120, "pct_le_128": 100.0, "pct_le_256": 100.0},
            "bio_tags": {
                "total_tokens": 100,
                "O": {"count": 80, "ratio": 0.8},
                "B-T": {"count": 10, "ratio": 0.1},
                "I-T": {"count": 10, "ratio": 0.1},
            },
        }

    splits = {
        sp: {
            "num_rows": n,
            "null_or_empty_text": 0,
            "unique_normalized_texts": n - 2,
            "intra_split_duplicates": 2,
            "span_buckets": {
                "clean": {"count": n // 2, "ratio": 0.5},
                "single": {"count": n // 4, "ratio": 0.25},
                "multi": {"count": n - (n // 2) - (n // 4), "ratio": 0.25},
            },
            "syllable_level": _lvl(),
            "word_level": _lvl(),
        }
        for sp, n in [("train", 8844), ("dev", 1106), ("test", 1106)]
    }
    oracle = {
        "syllable": {sp: {"P": 0.995, "R": 0.994, "F1": 0.994} for sp in ("train", "dev", "test")},
        "word": {sp: {"P": 0.991, "R": 0.990, "F1": 0.990} for sp in ("train", "dev", "test")},
    }
    overlap = {"train_dev_overlap": 10, "train_test_overlap": 12, "dev_test_overlap": 2}

    return {
        "dataset": "ViHOS (phusroyal/ViHOS)",
        "data_root": "/content/ViHOS/data",
        "splits": splits,
        "cross_split_overlap_normalized": overlap,
        "oracle_alignment": oracle,
        "environment": {
            "python": "3.10.12",
            "torch": "2.5.1+cu121",
            "cuda_available": True,
            "cuda_version": "12.1",
            "bf16_supported": True,
            "gpu_name": "Tesla T4",
            "gpu_total_vram_mb": 15102.0,
            "transformers": "4.46.0",
            "pytorch_crf": "0.7.2",
        },
    }


def _sample_split_eval(num_samples: int, f1: float) -> dict:
    return {
        "num_samples": num_samples,
        "token_f1": f1 - 0.02,
        "char_metrics": {
            "clean": {"count": num_samples // 2, "P": 0.91, "R": 0.91, "F1": 0.91},
            "single": {"count": num_samples // 4, "P": 0.72, "R": 0.74, "F1": 0.71},
            "multi": {"count": num_samples // 4, "P": 0.75, "R": 0.73, "F1": 0.72},
            "span_only": {"count": num_samples // 2, "P": 0.73, "R": 0.73, "F1": 0.715},
            "all": {"count": num_samples, "P": f1 + 0.01, "R": f1 - 0.01, "F1": f1},
        },
        "bio_metrics": {
            "total_tokens": num_samples * 10,
            "accuracy": 0.92,
            "macro_f1": 0.78,
            "invalid_bio_transitions": 4,
            "per_tag": {
                "O": {"precision": 0.95, "recall": 0.96, "f1": 0.955, "support": 800},
                "B-T": {"precision": 0.74, "recall": 0.71, "f1": 0.725, "support": 120},
                "I-T": {"precision": 0.68, "recall": 0.65, "f1": 0.665, "support": 80},
            },
            "confusion_matrix": {
                "labels": ["O", "B-T", "I-T"],
                "matrix": [[768, 20, 12], [25, 85, 10], [15, 13, 52]],
            },
        },
        "telemetry": {
            "runtime_seconds": 3.21,
            "samples_per_second": 344.55,
            "peak_allocated_mb": 512.4,
            "peak_reserved_mb": 768.0,
        },
    }


def _sample_model_summary(model_key: str, display_name: str, level: str, test_f1: float) -> dict:
    splits = {"dev": _sample_split_eval(1106, test_f1 + 0.01), "test": _sample_split_eval(1106, test_f1)}

    extra = {}
    if model_key == "bilstm_crf":
        extra = {
            "vocab_size": 7500,
            "phow2v_loaded": True,
            "phow2v_path": "/content/word2vec_vi_syllables_100dims.txt",
            "phow2v_hits": 6800,
            "phow2v_hit_rate": 90.67,
        }

    return {
        "model_key": model_key,
        "display_name": display_name,
        "level": level,
        "seed": 42,
        "precision": "fp16" if model_key != "bilstm_crf" else "fp32",
        "num_parameters": 135000000 if model_key != "bilstm_crf" else 1200000,
        "hyperparameters": {
            "MODEL_NAME": display_name,
            "MAX_LEN": 256,
            "BATCH_SIZE": 16,
            "GRAD_ACCUM_STEPS": 1,
            "LR": 2e-5,
            "WEIGHT_DECAY": 0.01,
            "EPOCHS": 10,
            "PATIENCE": 3,
            "EMBEDDING_DIM": 100,
            "HIDDEN_DIM": 256,
            "NUM_LAYERS": 2,
            "DROPOUT": 0.3,
        },
        "extra_info": extra,
        "best_epoch": 3,
        "best_dev_all_f1": round(test_f1 + 0.01, 4),
        "stopped_epoch": 6,
        "early_stopped": True,
        "total_train_eval_seconds": 180.5,
        "epoch_history": [
            {
                "epoch": 1,
                "train_loss": 0.45,
                "dev_loss": 0.31,
                "train_seconds": 25.0,
                "train_peak_vram": {"peak_allocated_mb": 1950.5, "peak_reserved_mb": 2200.0},
                "dev_token_f1": 0.70,
                "dev_single_f1": 0.68,
                "dev_multi_f1": 0.66,
                "dev_all_f1": test_f1 - 0.02,
            }
        ],
        "final_evaluation": {"best_epoch": 3, "splits": splits},
    }


class GenerateReportTests(unittest.TestCase):
    def test_manifest_only_incremental_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            results_dir = tmp_dir / "colab_results"
            save_json(_sample_manifest(), results_dir / "vihos_manifest.json")
            out_md = tmp_dir / "NLP-34_ViHOS_Reproduction_Report.md"

            generate_markdown_report(results_dir=results_dir, output_path=out_md)
            text = out_md.read_text(encoding="utf-8")

            self.assertIn("NLP-34: Báo cáo Tái lập ViHOS", text)
            self.assertIn("Tesla T4", text)
            self.assertIn("Oracle Alignment Sanity Check", text)
            self.assertIn("Chưa có kết quả cho `phobert`", text)
            self.assertIn("PhoBERT_Base (Paper EACL 2023)", text)

    def test_single_model_partial_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            results_dir = tmp_dir / "colab_results"
            save_json(_sample_manifest(), results_dir / "vihos_manifest.json")
            save_json(
                _sample_model_summary("phobert", "vinai/phobert-base-v2", "word", 0.7612),
                results_dir / "phobert" / "training_summary.json",
            )
            out_md = tmp_dir / "NLP-34_ViHOS_Reproduction_Report.md"

            generate_markdown_report(results_dir=results_dir, output_path=out_md)
            text = out_md.read_text(encoding="utf-8")

            self.assertIn("`vinai/phobert-base-v2`", text)
            self.assertIn("BIO Confusion Matrix", text)
            self.assertIn("Chưa có kết quả cho `xlmr`", text)
            self.assertIn("Chưa có kết quả cho `bilstm_crf`", text)
            self.assertIn("`vinai/phobert-base-v2` (NLP-34 Colab)", text)

    def test_full_three_models_and_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            results_dir = tmp_dir / "colab_results"
            save_json(_sample_manifest(), results_dir / "vihos_manifest.json")
            save_json(
                _sample_model_summary("phobert", "vinai/phobert-base-v2", "word", 0.7612),
                results_dir / "phobert" / "training_summary.json",
            )
            save_json(
                _sample_model_summary("xlmr", "xlm-roberta-base", "syllable", 0.7501),
                results_dir / "xlmr" / "training_summary.json",
            )
            save_json(
                _sample_model_summary("bilstm_crf", "BiLSTM-CRF (syllable)", "syllable", 0.7420),
                results_dir / "bilstm_crf" / "training_summary.json",
            )
            save_json(
                {
                    "models": ["PhoBERT", "XLM-R", "BiLSTM-CRF"],
                    "rows": [
                        {
                            "comment": "Bấp bênh vl thế",
                            "PhoBERT": ["vl"],
                            "XLM-R": ["vl"],
                            "BiLSTM-CRF": ["vl"],
                        }
                    ],
                },
                results_dir / "sample_comments_comparison.json",
            )
            out_md = tmp_dir / "NLP-34_ViHOS_Reproduction_Report.md"

            generate_markdown_report(results_dir=results_dir, output_path=out_md)
            text = out_md.read_text(encoding="utf-8")

            self.assertIn("`vinai/phobert-base-v2` (NLP-34 Colab)", text)
            self.assertIn("`xlm-roberta-base` (NLP-34 Colab)", text)
            self.assertIn("`BiLSTM-CRF (syllable)` (NLP-34 Colab)", text)
            self.assertIn("Bấp bênh vl thế", text)
            self.assertIn("6800/7500", text)
            self.assertNotIn("Các mô hình chưa có kết quả", text)


if __name__ == "__main__":
    unittest.main()
