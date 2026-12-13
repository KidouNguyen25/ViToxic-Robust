import unittest

try:
    import torch

    from vitoxic_robust.models.dualsense import (
        IGNORE,
        SPANS,
        DualSenseConfig,
        DualSenseFS,
        masked_loss,
    )
except ImportError:
    torch = None


def _batch(cfg, b=3, lc=40, lt=10):
    g = torch.Generator().manual_seed(0)
    token_mask = torch.ones(b, lt, dtype=torch.bool)
    token_mask[1, 7:] = False
    spans = torch.zeros(b, lt, 2, dtype=torch.long)
    spans[:, 1:, 0] = torch.arange(1, lt) * 3
    spans[:, 1:, 1] = torch.arange(1, lt) * 3 + 3
    return (
        torch.randint(1, cfg.char_vocab_size, (b, lc), generator=g),
        torch.randint(1, cfg.subword_vocab_size, (b, lt), generator=g),
        spans,
        token_mask,
    )


@unittest.skipIf(torch is None, "torch not installed")
class DualSenseFSTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = DualSenseConfig(
            subword_vocab_size=100, d_model=32, n_layers=1, n_heads=2, ffn_dim=64, max_tokens=16
        )
        self.model = DualSenseFS(self.cfg)
        self.batch = _batch(self.cfg)

    def _labels(self):
        span = torch.tensor([[0, 0], [2, 3], [1, 1]])
        labels = {
            "behavior": torch.tensor([0, 2, 3]),
            "target_state": torch.tensor([2, 0, IGNORE]),
            "target_basis": torch.tensor([[-1.0, -1.0], [0.0, 1.0], [1.0, 0.0]]),
        }
        labels.update({name: span.clone() for name in SPANS})
        return labels

    def test_output_shapes_and_padding_mask(self):
        out = self.model(*self.batch)
        self.assertEqual(out["behavior"].shape, (3, 4))
        self.assertEqual(out["target_state"].shape, (3, 3))
        self.assertEqual(out["target_basis"].shape, (3, 2))
        self.assertEqual(out["trigger_start"].shape, (3, 10))
        self.assertTrue((out["context_end"][1, 7:] == -1e4).all())

    def test_backward_reaches_both_encoders(self):
        losses = masked_loss(self.model(*self.batch), self._labels())
        self.assertTrue(torch.isfinite(losses["total"]))
        losses["total"].backward()
        for name in ("char_encoder.embed.weight", "subword_encoder.embed.weight"):
            grad = dict(self.model.named_parameters())[name].grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0.0)

    def test_fully_masked_tasks_give_zero_not_nan(self):
        labels = self._labels()
        labels["behavior"] = torch.full((3,), IGNORE)
        labels["target_basis"] = torch.full((3, 2), -1.0)
        labels["basis"] = torch.full((3, 2), IGNORE)
        losses = masked_loss(self.model(*self.batch), labels)
        for key in ("behavior", "target_basis", "basis"):
            self.assertEqual(losses[key].item(), 0.0)
        self.assertTrue(torch.isfinite(losses["total"]))

    def test_masked_sample_does_not_change_loss(self):
        out = self.model(*self.batch)
        labels = self._labels()
        full = masked_loss(out, labels)["target_state"]
        labels["target_state"] = torch.tensor([2, 0, 1])
        labels["target_state"][2] = IGNORE
        again = masked_loss(out, labels)["target_state"]
        self.assertAlmostEqual(full.item(), again.item(), places=6)


if __name__ == "__main__":
    unittest.main()
