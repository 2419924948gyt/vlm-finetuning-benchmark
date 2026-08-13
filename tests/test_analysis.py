import tempfile
import unittest
from pathlib import Path

from src.vlm_benchmark.analysis import summarize_predictions, summary_markdown
from src.vlm_benchmark.dataset import save_jsonl


class AnalysisTest(unittest.TestCase):
    def test_summarize_predictions_groups_by_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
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
                path,
            )

            summary = summarize_predictions(path)

            self.assertEqual(summary["overall"]["n"], 1)
            self.assertEqual(summary["overall"]["semantic_score"], 1.0)
            self.assertIn("semantic_score", summary["confidence_intervals"])
            self.assertEqual(summary["groups"]["change_type"]["water"]["n"], 1)
            self.assertEqual(summary["groups"]["difficulty"]["hard"]["n"], 1)

    def test_summary_markdown_includes_uncertainty_and_worst_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            rows = []
            for index in range(5):
                rows.append(
                    {
                        "question": "Is there water expansion?",
                        "prediction": "No visible expansion is observed.",
                        "reference": "No obvious water-body expansion is visible.",
                        "category": "remote_sensing_change",
                        "image": f"image_{index}.png",
                        "model": "mock",
                        "backend": "mock",
                        "task_type": "change_presence",
                        "change_type": "water",
                        "answer_polarity": "negative",
                        "difficulty": "hard",
                        "source": "unit",
                    }
                )
            save_jsonl(rows, path)

            markdown = summary_markdown(summarize_predictions(path))

            self.assertIn("## Bootstrap 95% CI", markdown)
            self.assertIn("## Worst Slices", markdown)
            self.assertIn("| change_type | water | 5 | semantic_score |", markdown)


if __name__ == "__main__":
    unittest.main()
