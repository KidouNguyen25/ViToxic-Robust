"""Unit tests for shared NLP-15 normalization and metrics utilities."""

import unittest

from src.common import compute_classification_metrics, format_input_text, normalize_prediction


class CommonTests(unittest.TestCase):
    def test_format_input_text_handles_none_and_prefix(self) -> None:
        self.assertEqual(format_input_text("abc", "hate-speech-detection: "), "hate-speech-detection: abc")
        self.assertEqual(format_input_text(None, "hate-speech-detection: "), "hate-speech-detection: ")

    def test_normalize_prediction_exact_and_fallback(self) -> None:
        self.assertEqual(normalize_prediction("  hate \n"), ("HATE", True, True))
        self.assertEqual(normalize_prediction("CLEAN"), ("CLEAN", True, True))
        self.assertEqual(normalize_prediction("Label: offensive."), ("OFFENSIVE", True, False))
        self.assertEqual(normalize_prediction("unknown output"), ("CLEAN", False, False))

    def test_compute_classification_metrics(self) -> None:
        y_true = ["CLEAN", "OFFENSIVE", "HATE", "HATE"]
        y_pred = ["CLEAN", "OFFENSIVE", "HATE", "OFFENSIVE"]
        res = compute_classification_metrics(y_true, y_pred)
        self.assertAlmostEqual(res["accuracy"], 0.75)
        self.assertEqual(res["per_class"]["HATE"]["support"], 2)
        self.assertEqual(res["per_class"]["HATE"]["recall"], 0.5)
        self.assertEqual(res["confusion_matrix"]["labels"], ["CLEAN", "OFFENSIVE", "HATE"])
        self.assertEqual(res["confusion_matrix"]["matrix"], [[1, 0, 0], [0, 1, 0], [0, 1, 1]])


if __name__ == "__main__":
    unittest.main()
