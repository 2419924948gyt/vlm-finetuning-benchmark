import subprocess
import unittest
from unittest.mock import Mock, patch

from scripts import run_quality_gate


class QualityGateTest(unittest.TestCase):
    def test_run_step_captures_output_by_default(self):
        completed = subprocess.CompletedProcess(
            args=["python", "ok.py"],
            returncode=0,
            stdout="hidden",
            stderr="",
        )

        with patch("scripts.run_quality_gate.subprocess.run", return_value=completed) as run:
            with patch("builtins.print"):
                run_quality_gate._run_step(1, ["python", "ok.py"], verbose=False)

        self.assertTrue(run.call_args.kwargs["capture_output"])
        self.assertTrue(run.call_args.kwargs["text"])

    def test_run_step_prints_captured_output_on_failure(self):
        completed = subprocess.CompletedProcess(
            args=["python", "fail.py"],
            returncode=2,
            stdout="details",
            stderr="error",
        )
        printer = Mock()

        with patch("scripts.run_quality_gate.subprocess.run", return_value=completed):
            with patch("builtins.print", side_effect=printer):
                with self.assertRaises(subprocess.CalledProcessError):
                    run_quality_gate._run_step(1, ["python", "fail.py"], verbose=False)

        printed = "\n".join(str(call.args[0]) for call in printer.call_args_list if call.args)
        self.assertIn("--- stdout ---", printed)
        self.assertIn("details", printed)
        self.assertIn("--- stderr ---", printed)
        self.assertIn("error", printed)


if __name__ == "__main__":
    unittest.main()
