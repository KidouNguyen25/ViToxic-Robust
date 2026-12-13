import unittest

try:
    from vitoxic_robust.models.dualsense import IGNORE
    from vitoxic_robust.pipelines.train_dualsense import build_labels, char_to_token_span
except ImportError:
    build_labels = None

SPANS = [(0, 0), (0, 3), (4, 7), (8, 11), (0, 0)]
TEXT = "mày ngu quá"


def span(a, b):
    return {"char_start": a, "char_end": b, "text": TEXT[a:b]}


@unittest.skipIf(build_labels is None, "torch or yaml not installed")
class TrainLabelTest(unittest.TestCase):
    def test_char_to_token_span(self):
        self.assertEqual(char_to_token_span(SPANS, 4, 7), (2, 2))
        self.assertEqual(char_to_token_span(SPANS, 0, 11), (1, 3))
        self.assertEqual(char_to_token_span(SPANS, 20, 25), (IGNORE, IGNORE))

    def test_normal_comment_supervises_behavior_only(self):
        lab = build_labels({"events": []}, SPANS)
        self.assertEqual(lab["behavior"], 0)
        self.assertEqual(lab["target_state"], IGNORE)
        self.assertEqual(lab["trigger"], (IGNORE, IGNORE))
        self.assertEqual(lab["target_basis"], [-1.0, -1.0])

    def test_most_severe_event_and_nullable_spans(self):
        events = [
            {"behavior": "PROFANITY", "target_state": "NO_TARGET", "target_basis": None,
             "trigger_spans": [span(8, 11)], "context_span": span(8, 11)},
            {"behavior": "ATTACK", "target_state": "EXPLICIT", "target_basis": "NON_IDENTITY",
             "target_span": span(0, 3), "trigger_spans": [span(4, 7)], "context_span": span(0, 7)},
        ]
        lab = build_labels({"events": events}, SPANS)
        self.assertEqual(lab["behavior"], 2)
        self.assertEqual(lab["trigger"], (2, 2))
        self.assertEqual(lab["target"], (1, 1))
        self.assertEqual(lab["basis"], (0, 0))
        self.assertEqual(lab["target_basis"], [1.0, 0.0])

    def test_unknown_basis_is_masked(self):
        events = [{"behavior": "ATTACK", "target_state": "UNKNOWN", "target_basis": None,
                   "trigger_spans": [], "context_span": span(0, 11)}]
        lab = build_labels({"events": events}, SPANS)
        self.assertEqual(lab["target_state"], IGNORE)
        self.assertEqual(lab["trigger"], (0, 0))
        self.assertEqual(lab["target"], (IGNORE, IGNORE))
        self.assertEqual(lab["target_basis"], [-1.0, -1.0])


if __name__ == "__main__":
    unittest.main()
