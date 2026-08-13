import tempfile
import unittest
from pathlib import Path

from scripts.plan_dataset_expansion import TARGET_CHANGE_TYPES, expansion_plan
from src.vlm_benchmark.dataset import VLMSample, save_jsonl


class DatasetExpansionPlanTest(unittest.TestCase):
    def test_expansion_plan_reports_gap_for_each_target_type(self):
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
                    ).to_dict()
                ],
                path,
            )

            plan = expansion_plan(path, target_per_change_type=5, target_positive_ratio=0.4)

            self.assertEqual(len(plan["rows"]), len(TARGET_CHANGE_TYPES))
            building = next(row for row in plan["rows"] if row["change_type"] == "building")
            water = next(row for row in plan["rows"] if row["change_type"] == "water")
            self.assertEqual(building["total_gap"], 4)
            self.assertEqual(water["total_gap"], 5)
            self.assertEqual(building["target_positive"], 2)
            self.assertEqual(building["target_negative"], 3)


if __name__ == "__main__":
    unittest.main()
