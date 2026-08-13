import json
import tempfile
import unittest
from pathlib import Path

from scripts.aggregate_ablation_results import aggregate_ablation_results
from src.vlm_benchmark.dataset import save_jsonl


class AblationAggregationTest(unittest.TestCase):
    def test_aggregate_ablation_results_marks_finished_and_missing_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            finished_dir = root / "finished"
            finished_dir.mkdir()
            save_jsonl(
                [
                    {
                        "question": "Is there water expansion?",
                        "prediction": "No visible expansion is observed.",
                        "reference": "No obvious water-body expansion is visible.",
                        "category": "remote_sensing_change",
                        "image": "image.png",
                        "model": "mock",
                        "backend": "mock",
                        "task_type": "change_presence",
                        "change_type": "water",
                        "answer_polarity": "negative",
                        "difficulty": "hard",
                        "source": "unit",
                    }
                ],
                finished_dir / "predictions.jsonl",
            )
            plan = {
                "runs": [
                    {"run_id": "finished", "factor": "baseline", "value": "x", "output_dir": str(finished_dir)},
                    {"run_id": "missing", "factor": "rank", "value": "y", "output_dir": str(root / "missing")},
                ]
            }
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan), encoding="utf-8")

            rows = aggregate_ablation_results(plan_path)

            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["semantic_score"], 1.0)
            self.assertEqual(rows[1]["status"], "missing")


if __name__ == "__main__":
    unittest.main()
