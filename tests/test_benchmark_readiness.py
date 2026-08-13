import tempfile
import unittest
from pathlib import Path

from scripts.check_benchmark_readiness import readiness_checks
from src.vlm_benchmark.dataset import VLMSample, save_jsonl


class BenchmarkReadinessTest(unittest.TestCase):
    def test_small_dataset_is_not_ready_for_quality_claims(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            save_jsonl(
                [
                    VLMSample(
                        "images/sample_001.png",
                        "What changed?",
                        "A new building appears.",
                        "remote_sensing_change",
                        change_type="building",
                        answer_polarity="positive",
                        split_group="scene-1",
                    ).to_dict()
                ],
                path,
            )

            result = readiness_checks(path, min_samples=10, min_per_change_type=2)

            self.assertFalse(result["ready"])
            self.assertFalse(next(item for item in result["checks"] if item["name"] == "sample_count")["passed"])

    def test_readiness_checks_can_pass_with_balanced_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "samples.jsonl"
            rows = []
            for index, change_type in enumerate(["building", "water", "road", "damage"]):
                for polarity in ["positive", "negative"]:
                    rows.append(
                        VLMSample(
                            "images/sample_001.png",
                            f"Question {index} {polarity}",
                            "Answer.",
                            "remote_sensing_change",
                            task_type="change_presence",
                            change_type=change_type,
                            answer_polarity=polarity,
                            split_group=f"scene-{index}",
                            negative_of="base#0" if polarity == "negative" else "",
                            evidence_bbox="10,10,20,20",
                        ).to_dict()
                    )
            save_jsonl(rows, path)

            result = readiness_checks(path, min_samples=8, min_per_change_type=2, min_hard_negative_ratio=0.25)

            self.assertTrue(result["ready"])


if __name__ == "__main__":
    unittest.main()
