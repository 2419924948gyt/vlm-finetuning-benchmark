import unittest

from src.vlm_benchmark.dataset import VLMSample
from src.vlm_benchmark.inference import MockVLM


class InferenceMetadataTest(unittest.TestCase):
    def test_mock_predictions_preserve_sample_metadata(self):
        sample = VLMSample(
            image="images/sample_001.png",
            question="What changed?",
            answer="A new building appears.",
            category="remote_sensing_change",
            task_type="change_type",
            change_type="building",
            answer_polarity="positive",
            difficulty="easy",
            source="unit",
            split_group="scene",
        )

        prediction = MockVLM().predict([sample])[0].to_dict()

        self.assertEqual(prediction["task_type"], "change_type")
        self.assertEqual(prediction["change_type"], "building")
        self.assertEqual(prediction["difficulty"], "easy")
        self.assertEqual(prediction["split_group"], "scene")


if __name__ == "__main__":
    unittest.main()
