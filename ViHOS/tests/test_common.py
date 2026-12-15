"""Unit tests for shared NLP-34 ViHOS char-level and BIO metrics utilities."""

import unittest

from src.common import (
    char_prf1,
    compute_bio_metrics,
    count_contiguous_ranges,
    count_invalid_bio_transitions,
    evaluate_vihos,
)


class CommonTests(unittest.TestCase):
    def test_count_contiguous_ranges(self) -> None:
        self.assertEqual(count_contiguous_ranges([]), 0)
        self.assertEqual(count_contiguous_ranges([1, 2, 3]), 1)
        self.assertEqual(count_contiguous_ranges([1, 2, 5, 6, 7, 10]), 3)

    def test_char_prf1_clean_and_overlap(self) -> None:
        self.assertEqual(char_prf1([], []), (1.0, 1.0, 1.0))
        self.assertEqual(char_prf1([1, 2], []), (0.0, 0.0, 0.0))
        self.assertEqual(char_prf1([], [1, 2]), (0.0, 0.0, 0.0))
        p, r, f1 = char_prf1([1, 2, 3], [2, 3, 4, 5])
        self.assertAlmostEqual(p, 2 / 3)
        self.assertAlmostEqual(r, 2 / 4)
        self.assertAlmostEqual(f1, (2 * 2) / (3 + 4))

    def test_evaluate_vihos_buckets(self) -> None:
        preds = [[], [0, 1], [0, 1, 5]]
        golds = [[], [0, 1], [0, 1, 5, 6]]
        res = evaluate_vihos(preds, golds)
        self.assertEqual(res["clean"]["count"], 1)
        self.assertEqual(res["single"]["count"], 1)
        self.assertEqual(res["multi"]["count"], 1)
        self.assertEqual(res["span_only"]["count"], 2)
        self.assertEqual(res["all"]["count"], 3)
        self.assertAlmostEqual(res["clean"]["F1"], 1.0)
        self.assertAlmostEqual(res["single"]["F1"], 1.0)
        self.assertAlmostEqual(res["multi"]["F1"], 6 / 7)

    def test_count_invalid_bio_transitions(self) -> None:
        seqs = [
            ["O", "B-T", "I-T", "O"],
            ["I-T", "O", "I-T", "I-T"],
            ["B-T", "I-T", "O", "I-T"],
        ]
        self.assertEqual(count_invalid_bio_transitions(seqs), 3)

    def test_compute_bio_metrics(self) -> None:
        gold = [["O", "B-T", "I-T"], ["O", "I-T", "O"]]
        pred = [["O", "B-T", "O"], ["I-T", "I-T", "O"]]
        res = compute_bio_metrics(gold, pred)
        self.assertEqual(res["total_tokens"], 6)
        self.assertAlmostEqual(res["accuracy"], 4 / 6)
        self.assertEqual(res["invalid_bio_transitions"], 1)
        self.assertEqual(res["confusion_matrix"]["labels"], ["O", "B-T", "I-T"])
        self.assertEqual(res["confusion_matrix"]["matrix"], [[2, 0, 1], [0, 1, 0], [1, 0, 1]])
        self.assertEqual(res["per_tag"]["B-T"]["support"], 1)
        self.assertAlmostEqual(res["per_tag"]["B-T"]["f1"], 1.0)


if __name__ == "__main__":
    unittest.main()
