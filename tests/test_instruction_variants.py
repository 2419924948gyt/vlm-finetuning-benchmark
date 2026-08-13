import unittest

from scripts.make_instruction_variants import make_instruction_variants
from src.vlm_benchmark.dataset import VLMSample


class InstructionVariantsTest(unittest.TestCase):
    def test_generates_positive_and_negative_instruction_variants(self):
        samples = [
            VLMSample(
                "images/sample_001.png",
                "What changed?",
                "A new building-like structure appears.",
                "remote_sensing_change",
                task_type="change_type",
                change_type="building",
                answer_polarity="positive",
                source="unit",
                split_group="scene-1",
            ),
            VLMSample(
                "images/sample_002.png",
                "Is there water expansion?",
                "No obvious water-body expansion is visible.",
                "remote_sensing_change",
                task_type="change_presence",
                change_type="water",
                answer_polarity="negative",
                source="unit",
                split_group="scene-2",
            ),
        ]

        variants = make_instruction_variants(samples)

        self.assertGreaterEqual(len(variants), 4)
        self.assertIn("positive", {sample.answer_polarity for sample in variants})
        self.assertIn("negative", {sample.answer_polarity for sample in variants})
        self.assertTrue(all(sample.source.startswith("instruction_variant:") for sample in variants))


if __name__ == "__main__":
    unittest.main()
