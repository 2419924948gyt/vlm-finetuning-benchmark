import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from scripts.write_experiment_manifest import main
from src.vlm_benchmark.manifest import build_manifest, sha256_file


class ManifestTest(unittest.TestCase):
    def test_manifest_records_input_hashes_and_missing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.txt"
            path.write_text("abc", encoding="utf-8")

            manifest = build_manifest(
                "unit",
                command=["python", "run.py"],
                inputs=[str(path)],
                outputs=[str(Path(tmp) / "missing.txt")],
                metadata={"factor": "baseline"},
            )

            self.assertEqual(manifest["inputs"][0]["sha256"], sha256_file(path))
            self.assertFalse(manifest["outputs"][0]["exists"])
            self.assertEqual(manifest["metadata"]["factor"], "baseline")

    def test_manifest_cli_accepts_metadata_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata = root / "metadata.json"
            output = root / "manifest.json"
            metadata.write_text('{"container":"unit"}', encoding="utf-8")

            with patch(
                "sys.argv",
                [
                    "write_experiment_manifest.py",
                    "--run-id",
                    "unit",
                    "--output",
                    str(output),
                    "--command",
                    "python infer.py",
                    "--metadata-file",
                    str(metadata),
                ],
            ):
                with patch("builtins.print"):
                    main()

            self.assertIn('"container": "unit"', output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
