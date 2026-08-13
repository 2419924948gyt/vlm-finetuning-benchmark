import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_ablation_training import main as run_main


class RunAblationTrainingTest(unittest.TestCase):
    def test_filters_by_run_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "runs": [
                            {"run_id": "a", "factor": "baseline", "value": "a", "command": ["python", "-V"]},
                            {"run_id": "b", "factor": "rank", "value": "b", "command": ["python", "-V"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            import sys

            old_argv = sys.argv
            calls = []
            try:
                sys.argv = ["run_ablation_training.py", "--plan", str(plan), "--run-id", "b"]
                with patch("subprocess.run", side_effect=lambda command, check: calls.append(command)):
                    run_main()
            finally:
                sys.argv = old_argv

            self.assertEqual(calls, [["python", "-V"]])


if __name__ == "__main__":
    unittest.main()
