import tempfile
import unittest
from collections import Counter
from pathlib import Path

from scripts.generate_synthetic_change_dataset import CHANGE_TYPES, generate_dataset
from scripts.make_balanced_eval_subset import make_subset
from src.vlm_benchmark.dataset import save_jsonl


class BalancedEvalSubsetTest(unittest.TestCase):
    def test_make_subset_balances_change_type_and_polarity_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_dir = Path(tmp) / "images"
            samples = generate_dataset(image_dir, per_change_type=6, seed=5)
            jsonl = Path(tmp) / "synthetic.jsonl"
            save_jsonl([sample.to_dict() for sample in samples], jsonl)

            subset = make_subset(jsonl, per_cell=2, seed=9)

            counts = Counter((sample.change_type, sample.answer_polarity) for sample in subset)
            self.assertEqual(len(subset), len(CHANGE_TYPES) * 2 * 2)
            self.assertTrue(all(value == 2 for value in counts.values()))
            self.assertTrue(all(sample.evidence_bbox for sample in subset))


if __name__ == "__main__":
    unittest.main()
