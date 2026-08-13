import tempfile
import unittest
from pathlib import Path

from scripts.make_hard_negatives import make_hard_negatives
from src.vlm_benchmark.curation import dataset_audit
from src.vlm_benchmark.dataset import VLMSample, load_samples, save_jsonl, validate_sample


class DatasetCurationTest(unittest.TestCase):
    def test_old_schema_loads_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            save_jsonl(
                [
                    {
                        "image": "images/sample_001.png",
                        "question": "What changed?",
                        "answer": "A new building appears.",
                        "category": "remote_sensing_change",
                    }
                ],
                path,
            )

            sample = load_samples(path)[0]

            self.assertEqual(sample.task_type, "other")
            self.assertEqual(sample.change_type, "unknown")
            self.assertEqual(sample.difficulty, "medium")

    def test_invalid_metadata_is_rejected(self):
        errors = validate_sample(
            {
                "image": "x.png",
                "question": "q",
                "answer": "a",
                "category": "c",
                "change_type": "spaceship",
            }
        )

        self.assertIn("unknown_change_type=spaceship", errors)

    def test_hard_negative_generation_skips_true_change_type(self):
        samples = [
            VLMSample(
                image="images/sample_001.png",
                question="What changed?",
                answer="A new building-like structure appears.",
                category="remote_sensing_change",
                change_type="building",
                source="unit",
            )
        ]

        negatives = make_hard_negatives(samples)

        self.assertTrue(negatives)
        self.assertNotIn("building", {sample.change_type for sample in negatives})
        self.assertTrue(all(sample.answer_polarity == "negative" for sample in negatives))
        self.assertTrue(all(sample.difficulty == "hard" for sample in negatives))

    def test_dataset_audit_counts_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            save_jsonl(
                [
                    VLMSample(
                        image="images/sample_001.png",
                        question="Is there water expansion?",
                        answer="No obvious water-body expansion is visible.",
                        category="remote_sensing_change",
                        task_type="change_presence",
                        change_type="water",
                        answer_polarity="negative",
                        difficulty="hard",
                        source="unit",
                        split_group="scene-1",
                    ).to_dict()
                ],
                path,
            )

            audit = dataset_audit(path)

            self.assertEqual(audit["samples"], 1)
            self.assertEqual(audit["change_type_counts"]["water"], 1)
            self.assertEqual(audit["split_groups"]["scene-1"], 1)


if __name__ == "__main__":
    unittest.main()
