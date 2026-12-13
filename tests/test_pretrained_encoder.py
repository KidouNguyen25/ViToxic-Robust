import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from transformers import BertConfig, BertModel
except ImportError:
    torch = None

if torch is not None:
    from vitoxic_robust.models.dualsense import DualSenseConfig, DualSenseFS, masked_loss
    from vitoxic_robust.tokenizer import ViToxicTokenizer, collate, train_tokenizer

CORPUS = ["xin chao cac ban", "thang nay ngu qua", "hom nay troi dep", "ban oi di choi khong"] * 20


@unittest.skipIf(torch is None, "model extras not installed")
class PretrainedEncoderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = train_tokenizer([("train", t) for t in CORPUS], Path(self.tmp.name) / "tok", vocab_size=60)
        self.own = ViToxicTokenizer(path)
        self.fairseq = ViToxicTokenizer(path, id_offset=1, cls_id=0, eos_id=2, unk_id=3)

    def tearDown(self):
        self.tmp.cleanup()

    def test_fairseq_ids_and_raw_offsets(self):
        raw = "xin  chao  ban"
        a, b = self.own.encode(raw), self.fairseq.encode(raw)
        self.assertEqual(b["token_ids"][0], 0)
        self.assertEqual(b["token_ids"][-1], 2)
        self.assertEqual(b["token_char_span"], a["token_char_span"])
        for x, y in zip(a["token_ids"][1:-1], b["token_ids"][1:-1], strict=True):
            self.assertEqual(y, x + 1)
        self.assertEqual("".join(raw[s:e] for s, e in b["token_char_span"][1:-1]).replace(" ", ""), "xinchaoban")

    def test_unknown_piece_maps_to_unk_id(self):
        ids = self.fairseq.encode("\u4e2d")["token_ids"]
        self.assertIn(3, ids)

    def test_forward_and_masked_loss_with_pretrained_encoder(self):
        encoder = BertModel(
            BertConfig(
                vocab_size=self.fairseq.vocab_size + 2, hidden_size=32, num_hidden_layers=3,
                num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
            ),
            add_pooling_layer=False,
        )
        cfg = DualSenseConfig(d_model=32, encoder_layer=-3)
        model = DualSenseFS(cfg, encoder)
        texts = ["xin chao", "thang nay ngu qua"]
        batch = collate([self.fairseq.encode(t) for t in texts], texts, cfg.char_vocab_size)
        out = model(*batch)
        self.assertEqual(out["trigger_start"].shape, (2, batch[1].size(1)))
        labels = {"behavior": torch.tensor([0, 2]), "trigger": torch.tensor([[0, 0], [1, 2]])}
        loss = masked_loss(out, labels)["total"]
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.subword_encoder.model.embeddings.word_embeddings.weight.grad)


if __name__ == "__main__":
    unittest.main()
