import unittest

from evaluate_file import _build_report
from src.vlm_benchmark.analysis import load_prediction_scores
from src.vlm_benchmark.dataset import save_jsonl
import tempfile
from pathlib import Path


class EvaluateFileReportTest(unittest.TestCase):
    def test_error_cases_use_diagnostic_errors_not_exact_match(self):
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
                    },
                    {
                        "question": "Is there water expansion?",
                        "prediction": "A new road is visible.",
                        "reference": "No obvious water-body expansion is visible.",
                        "category": "remote_sensing_change",
                        "image": "image.png",
                    },
                ],
                path,
            )

            report = _build_report(str(path), load_prediction_scores(path), max_error_cases=10)

            self.assertNotIn("No visible expansion is observed.", report.split("## Error Cases", maxsplit=1)[1])
            self.assertIn("A new road is visible.", report)
            self.assertIn("## Confusion Matrices", report)
            self.assertIn("### polarity", report)
            self.assertIn("### change_type", report)


if __name__ == "__main__":
    unittest.main()
