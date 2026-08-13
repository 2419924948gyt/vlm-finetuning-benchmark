import tempfile
import unittest
from pathlib import Path

from scripts.filter_dataset import _parse_predicate
from src.vlm_benchmark.dataset import load_samples, save_jsonl


class FilterDatasetTest(unittest.TestCase):
    def test_parse_predicate(self):
        self.assertEqual(_parse_predicate("answer_polarity=positive"), ("answer_polarity", "positive"))

    def test_filter_dataset_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.jsonl"
            output = root / "filtered.jsonl"
            save_jsonl(
                [
                    {
                        "image": "a.png",
                        "question": "q",
                        "answer": "a",
                        "category": "c",
                        "answer_polarity": "positive",
                    },
                    {
                        "image": "b.png",
                        "question": "q",
                        "answer": "a",
                        "category": "c",
                        "answer_polarity": "negative",
                    },
                ],
                source,
            )

            import sys
            from scripts.filter_dataset import main as filter_main

            old_argv = sys.argv
            try:
                sys.argv = [
                    "filter_dataset.py",
                    "--input",
                    str(source),
                    "--output",
                    str(output),
                    "--where",
                    "answer_polarity=positive",
                ]
                filter_main()
            finally:
                sys.argv = old_argv

            samples = load_samples(output)
            self.assertEqual(len(samples), 1)
            self.assertEqual(samples[0].answer_polarity, "positive")


if __name__ == "__main__":
    unittest.main()
