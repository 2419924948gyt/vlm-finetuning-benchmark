import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_qwen_benchmark_eval import main


class QwenBenchmarkEvalTest(unittest.TestCase):
    def test_qwen_benchmark_eval_builds_parameterized_commands(self):
        calls = []

        def fake_run(command):
            calls.append(command)

        with tempfile.TemporaryDirectory() as tmp:
            with patch("sys.argv", [
                "run_qwen_benchmark_eval.py",
                "--run-id",
                "unit",
                "--input",
                "eval.jsonl",
                "--output-dir",
                tmp,
                "--model",
                "/models/qwen",
                "--adapter-path",
                "adapter/checkpoint-1",
                "--load-in-4bit",
            ]):
                with patch("scripts.run_qwen_benchmark_eval._run", side_effect=fake_run):
                    with patch("scripts.run_qwen_benchmark_eval.model_source_status", return_value={"source": "unit"}):
                        with patch("builtins.print"):
                            main()

        infer = calls[0]
        self.assertIn("--adapter-path", infer)
        self.assertIn("adapter/checkpoint-1", infer)
        self.assertIn(str(Path(tmp) / "unit_predictions.jsonl"), infer)
        self.assertEqual(calls[-1][0:2], ["python", "scripts/write_experiment_manifest.py"])


if __name__ == "__main__":
    unittest.main()
