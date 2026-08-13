import tempfile
import unittest
from pathlib import Path

from scripts.check_benchmark_readiness import readiness_checks
from scripts.generate_synthetic_change_dataset import CHANGE_TYPES, generate_dataset
from src.vlm_benchmark.curation import dataset_audit
from src.vlm_benchmark.dataset import save_jsonl


class SyntheticChangeDatasetTest(unittest.TestCase):
    def test_generate_balanced_synthetic_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            image_dir = Path(tmp) / "images"
            samples = generate_dataset(image_dir, per_change_type=4, seed=1)
            jsonl = Path(tmp) / "synthetic.jsonl"
            save_jsonl([sample.to_dict() for sample in samples], jsonl)

            audit = dataset_audit(jsonl)
            readiness = readiness_checks(jsonl, min_samples=24, min_per_change_type=4, min_hard_negative_ratio=0.25)

            self.assertEqual(len(samples), len(CHANGE_TYPES) * 4)
            self.assertEqual(audit["polarity_counts"]["positive"], 12)
            self.assertEqual(audit["polarity_counts"]["negative"], 12)
            self.assertEqual(audit["evidence_bbox_count"], len(samples))
            self.assertTrue(all(sample.evidence_bbox for sample in samples))
            self.assertTrue(all(sample.decoy_change_type for sample in samples if sample.answer_polarity == "negative"))
            self.assertTrue(readiness["ready"])


if __name__ == "__main__":
    unittest.main()
