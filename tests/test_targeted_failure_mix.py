import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from scripts.generate_synthetic_change_dataset import generate_dataset
from scripts.make_targeted_failure_mix import DEFAULT_TARGET_TYPES, generate_targeted_samples, main
from src.vlm_benchmark.dataset import load_samples, save_jsonl


class TargetedFailureMixTest(unittest.TestCase):
    def test_generate_targeted_samples_balances_weak_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            samples = generate_targeted_samples(Path(tmp) / "images", per_change_type=4, seed=1)

        self.assertEqual(len(samples), len(DEFAULT_TARGET_TYPES) * 4)
        self.assertEqual(Counter(sample.answer_polarity for sample in samples), {"positive": 8, "negative": 8})
        self.assertEqual(set(sample.change_type for sample in samples), set(DEFAULT_TARGET_TYPES))
        self.assertTrue(all(sample.source == "synthetic_targeted_failure_mix" for sample in samples))
        self.assertTrue(all(sample.difficulty == "hard" for sample in samples))
        self.assertTrue(all(sample.evidence_bbox for sample in samples))
        self.assertTrue(all(sample.decoy_change_type for sample in samples if sample.answer_polarity == "negative"))

    def test_main_appends_targeted_samples_to_base_train_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = generate_dataset(root / "base_images", per_change_type=2, seed=2)
            input_path = root / "base.jsonl"
            output_path = root / "targeted_mix.jsonl"
            save_jsonl([sample.to_dict() for sample in base], input_path)

            with patch(
                "sys.argv",
                [
                    "make_targeted_failure_mix.py",
                    "--input",
                    str(input_path),
                    "--output",
                    str(output_path),
                    "--image-dir",
                    str(root / "targeted_images"),
                    "--target-change-types",
                    "damage",
                    "building",
                    "--per-change-type",
                    "2",
                    "--seed",
                    "3",
                ],
            ):
                main()

            mixed = load_samples(output_path)
        self.assertEqual(len(mixed), len(base) + 4)
        self.assertEqual(Counter(sample.source for sample in mixed)["synthetic_targeted_failure_mix"], 4)


if __name__ == "__main__":
    unittest.main()
