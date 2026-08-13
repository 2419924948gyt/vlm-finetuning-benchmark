import tempfile
import unittest
from pathlib import Path

from src.vlm_benchmark.dataset import save_jsonl
from src.vlm_benchmark.failure_analysis import benchmark_card, benchmark_card_markdown


class FailureAnalysisTest(unittest.TestCase):
    def test_benchmark_card_surfaces_risks_slices_and_failures(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            rows = []
            for index in range(3):
                rows.append(
                    {
                        "question": "Is there visible fire or burn damage?",
                        "prediction": "No visible water expansion is present.",
                        "reference": "Yes, fire or burn damage is visible.",
                        "category": "remote_sensing_change",
                        "image": f"fire_{index}.png",
                        "model": "candidate",
                        "backend": "mock",
                        "task_type": "change_presence",
                        "change_type": "fire",
                        "answer_polarity": "positive",
                        "difficulty": "hard",
                        "source": "unit",
                    }
                )
            for index in range(3):
                rows.append(
                    {
                        "question": "Is there visible vegetation growth?",
                        "prediction": "Yes, vegetation growth is visible.",
                        "reference": "Yes, vegetation growth is visible.",
                        "category": "remote_sensing_change",
                        "image": f"veg_{index}.png",
                        "model": "candidate",
                        "backend": "mock",
                        "task_type": "change_presence",
                        "change_type": "vegetation",
                        "answer_polarity": "positive",
                        "difficulty": "medium",
                        "source": "unit",
                    }
                )
            save_jsonl(rows, path)

            card = benchmark_card(path, min_slice_n=2, max_examples=2)
            markdown = benchmark_card_markdown(card)

            self.assertEqual(card["samples"], 6)
            self.assertEqual(len(card["representative_failures"]), 2)
            self.assertIn("change_type_confusion", [item["risk"] for item in card["risk_register"]])
            self.assertIn("fire", [item["value"] for item in card["slice_gaps"]])
            self.assertIn("## Representative Failures", markdown)
            self.assertIn("No visible water expansion is present.", markdown)

    def test_benchmark_card_includes_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.jsonl"
            candidate = Path(tmp) / "candidate.jsonl"
            common = {
                "question": "Is there a visible water-body expansion?",
                "reference": "No obvious water-body expansion is visible.",
                "category": "remote_sensing_change",
                "image": "image.png",
                "backend": "mock",
                "task_type": "change_presence",
                "change_type": "water",
                "answer_polarity": "negative",
                "difficulty": "hard",
                "source": "unit",
            }
            save_jsonl([{**common, "prediction": "Yes, water expansion is visible.", "model": "base"}], baseline)
            save_jsonl([{**common, "prediction": "No obvious water-body expansion is visible.", "model": "candidate"}], candidate)

            card = benchmark_card(candidate, baseline_path=baseline)

            comparison = card["baseline_comparison"]
            self.assertEqual(comparison["semantic_wins"], 1)
            self.assertEqual(comparison["semantic_losses"], 0)
            self.assertGreater(comparison["mean_semantic_delta"], 0)


if __name__ == "__main__":
    unittest.main()
