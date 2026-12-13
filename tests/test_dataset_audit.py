import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "audit_vihsd", Path(__file__).resolve().parents[1] / "scripts" / "audit_vihsd.py"
)
audit_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit_module)


class AuditTests(unittest.TestCase):
    def run_audit(self, records, expected=None):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.jsonl"
            path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                encoding="utf-8",
            )
            return audit_module.audit(
                path,
                fields={"id": "id", "text": "text", "label": "label", "split": "split"},
                label_map={'0': 'CLEAN', '1': 'OFFENSIVE', '2': 'HATE'},
                split_map={"train": "train", "dev": "validation", "test": "test"},
                expected_counts=expected or {"train": 1, "validation": 1, "test": 1},
            )

    def test_aggregate_and_normalized_leakage(self):
        result = self.run_audit([
            dict(id="PRIVATE-ID-1", text="Café test", label=0, split="train"),
            dict(id="2", text="  CAFE\u0301   TEST ", label=1, split="dev"),
            dict(id="3", text="Café test", label=2, split="test"),
        ])
        self.assertEqual(result["structural_status"], "PASS")
        self.assertEqual(result["exact_duplicates"]["cross_split_distinct_texts"]["train__test"], 1)
        self.assertEqual(result["normalized_duplicates"]["cross_split_distinct_texts"]["train__validation"], 1)
        self.assertEqual(result["exact_text_conflicting_labels"], 1)
        self.assertFalse(result["training_approval"])
        self.assertEqual(result["leakage_status"], "DETECTED")
        self.assertEqual(result["normalized_text_conflicting_labels"], 1)
        self.assertNotIn("PRIVATE-ID", json.dumps(result))
        self.assertNotIn("Café test", json.dumps(result, ensure_ascii=False))

    def test_invalid_rows_and_counts(self):
        result = self.run_audit([
            dict(id="1", text="", label=0, split="train"),
            dict(id="1", text="x", label=True, split="dev"),
            dict(id="3", text="y", label=2, split="other"),
        ])
        self.assertEqual(result["structural_status"], "FAIL")
        self.assertEqual(result["invalid_counts"], {
            "duplicate_id": 1, "null_or_blank_text": 1, "unknown_label": 1, "unknown_split": 1,
        })

    def test_within_split_duplicates(self):
        result = self.run_audit([
            dict(id="1", text="x", label=0, split="train"),
            dict(id="2", text="x", label=0, split="train"),
            dict(id="3", text="y", label=1, split="dev"),
            dict(id="4", text="z", label=2, split="test"),
        ], {"train": 2, "validation": 1, "test": 1})
        self.assertEqual(result["exact_duplicates"]["within_split_excess_rows"]["train"], 1)

    def test_near_duplicate_not_exact(self):
        result = self.run_audit([
            dict(id="1", text="abcdefghijklmnopqrstuvwx", label=0, split="train"),
            dict(id="2", text="abcdefghijklmnopqrstuvwy", label=0, split="dev"),
            dict(id="3", text="unrelated words", label=2, split="test"),
        ])
        self.assertEqual(result["normalized_duplicates"]["cross_split_distinct_texts"]["train__validation"], 0)
        self.assertEqual(result["near_duplicates"]["counts"]["train__validation"], 1)
        self.assertEqual(result["leakage_status"], "DETECTED")

    def test_budget_incomplete(self):
        from collections import Counter
        groups = {s: Counter({"train": 1, "test": 1})
                  for s in ("abcdefghijklmnopqrstuvwx", "abcdefghijklmnopqrstuvwy",
                            "abcdefghijklmnopqrstuvwz")}
        result = audit_module.near_duplicates(groups, budget=1)
        self.assertEqual(result["status"], "INCOMPLETE")
        self.assertEqual(result["posting_visits"], 1)

    def test_prefix_index_matches_brute_force(self):
        from collections import Counter
        import itertools
        import random
        rng = random.Random(42)
        base = "mot cau tieng viet de kiem tra"
        texts = {base}
        for _ in range(60):
            i = rng.randrange(len(base))
            texts.add(base[:i] + rng.choice("abcd") + base[i+1:])
        groups = {s: Counter({("train", "validation", "test")[i % 3]: 1})
                  for i, s in enumerate(sorted(texts))}
        expected = {a+"__"+b: 0 for a,b in itertools.combinations(audit_module.SPLITS,2)}
        for x,y in itertools.combinations(groups,2):
            a = {x[i:i+3] for i in range(len(x)-2)}
            b = {y[i:i+3] for i in range(len(y)-2)}
            if 5*len(a & b) >= 4*len(a | b):
                for p,q in itertools.combinations(audit_module.SPLITS,2):
                    if (groups[x][p] and groups[y][q]) or (groups[x][q] and groups[y][p]):
                        expected[p+"__"+q] += 1
        result = audit_module.near_duplicates(groups)
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["counts"], expected)

    def test_no_implicit_label_mapping(self):
        with self.assertRaises(ValueError):
            audit_module.audit("not-read", fields={"id":"id","text":"text","label":"label","split":"split"},
                label_map={"0":"CLEAN"}, split_map={}, expected_counts={})


if __name__ == "__main__":
    unittest.main()