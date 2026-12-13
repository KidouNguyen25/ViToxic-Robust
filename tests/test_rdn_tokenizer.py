import tempfile
import unicodedata
import unittest
from pathlib import Path

from vitoxic_robust.data.rdn import normalize, to_dual_span

try:
    import torch

    from vitoxic_robust.models.dualsense import DualSenseConfig, DualSenseFS
    from vitoxic_robust.tokenizer import ViToxicTokenizer, collate, train_tokenizer
except ImportError:
    torch = None

DECOMPOSED = unicodedata.normalize("NFD", "Việt Nam")


class RDNTest(unittest.TestCase):
    def test_raw_kept_and_nfc_aligned(self):
        r = normalize(DECOMPOSED)
        self.assertEqual(r.raw_text, DECOMPOSED)
        self.assertEqual(r.normalized_text, "Việt Nam")
        self.assertEqual(r.raw_span(0, 4), (0, len(DECOMPOSED.split(" ")[0])))
        self.assertEqual(r.normalization_mask[2], 1)
        self.assertEqual(r.normalization_mask[0], 0)

    def test_whitespace_and_zero_width(self):
        r = normalize("a  \n b​c")
        self.assertEqual(r.normalized_text, "a bc")
        self.assertEqual(r.raw_span(1, 2), (1, 5))
        self.assertEqual({e["op"] for e in r.transformation_log}, {"collapse_whitespace", "remove_zero_width"})

    def test_keeps_case_emoji_teencode_and_family_zwj(self):
        family = "\U0001f468‍\U0001f469"
        text = f"Hok chx KHUM {family} to6 \U0001f921"
        self.assertEqual(normalize(text).normalized_text, text)

    def test_span_mapping_and_dual_coordinates(self):
        text = "x \U0001f921 Việt"
        span = to_dual_span(text, 2, 3)
        self.assertEqual((span["byte_start"], span["byte_end"]), (2, 6))
        with self.assertRaises(ValueError):
            to_dual_span(text, 3, 99)
        r = normalize("a  b")
        self.assertEqual(r.normalized_span(3, 4), (2, 3))


@unittest.skipIf(torch is None, "torch/sentencepiece not installed")
class TokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        texts = ["mày ngu thật đấy tao sẽ đánh mày", "hok chx đi học khum", "bình thường thôi mà"] * 30
        path = train_tokenizer(
            [("train", t) for t in texts], Path(cls.tmp.name) / "sp", vocab_size=60
        )
        cls.tok = ViToxicTokenizer(path)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_refuses_non_train_split(self):
        with self.assertRaises(ValueError):
            train_tokenizer([("validation", "x")], Path(self.tmp.name) / "bad", vocab_size=60)

    def test_offsets_point_into_raw_text(self):
        raw = unicodedata.normalize("NFD", "mày ngu") + "  \U0001f921 đánh"
        enc = self.tok.encode(raw)
        self.assertEqual(enc["token_char_span"][0], (0, 0))
        spans = enc["token_char_span"][1:-1]
        self.assertTrue(all(0 <= s <= e <= len(raw) for s, e in spans))
        covered = "".join(raw[s:e] for s, e in spans)
        self.assertIn("ngu", unicodedata.normalize("NFC", covered))

    def test_collate_feeds_model(self):
        raws = ["mày ngu thật", "hok chx"]
        batch = collate([self.tok.encode(r) for r in raws], raws, 512)
        cfg = DualSenseConfig(
            subword_vocab_size=self.tok.vocab_size, d_model=32, n_layers=1, n_heads=2, ffn_dim=64
        )
        out = DualSenseFS(cfg)(*batch)
        self.assertEqual(out["behavior"].shape, (2, 4))


if __name__ == "__main__":
    unittest.main()
