import tempfile
import unittest
from pathlib import Path

from scripts.split_dataset import main as split_main
from src.vlm_benchmark.dataset import load_samples, save_jsonl


class SplitDatasetScriptTest(unittest.TestCase):
    def test_grouped_split_keeps_groups_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jsonl"
            train = root / "train.jsonl"
            val = root / "val.jsonl"
            rows = []
            for group in range(4):
                for item in range(2):
                    rows.append(
                        {
                            "image": f"image_{group}_{item}.png",
                            "question": "Is there a change?",
                            "answer": "Yes, a change is visible.",
                            "category": "remote_sensing_change",
                            "split_group": f"group_{group}",
                        }
                    )
            save_jsonl(rows, source)

            import sys

            old_argv = sys.argv
            try:
                sys.argv = [
                    "split_dataset.py",
                    "--input",
                    str(source),
                    "--train-output",
                    str(train),
                    "--val-output",
                    str(val),
                    "--val-ratio",
                    "0.5",
                    "--seed",
                    "7",
                    "--grouped-split",
                ]
                split_main()
            finally:
                sys.argv = old_argv

            train_groups = {sample.split_group for sample in load_samples(train)}
            val_groups = {sample.split_group for sample in load_samples(val)}
            self.assertTrue(train_groups)
            self.assertTrue(val_groups)
            self.assertFalse(train_groups & val_groups)


if __name__ == "__main__":
    unittest.main()
