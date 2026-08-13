import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.vlm_benchmark.model_paths import HF_QWEN_ID, _looks_like_model_dir, model_source_status, resolve_default_model


class ModelPathTest(unittest.TestCase):
    def test_explicit_qwen_model_path_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            (model_dir / "config.json").write_text("{}", encoding="utf-8")
            with patch.dict(os.environ, {"QWEN_MODEL_PATH": str(model_dir)}, clear=False):
                self.assertEqual(resolve_default_model(), str(model_dir))

    def test_missing_paths_fall_back_to_hf_id(self):
        with patch.dict(os.environ, {"QWEN_MODEL_PATH": ""}, clear=False):
            with patch("src.vlm_benchmark.model_paths.candidate_model_paths", return_value=[]):
                self.assertEqual(resolve_default_model(), HF_QWEN_ID)
                self.assertFalse(model_source_status()["is_local"])

    def test_inaccessible_candidate_path_is_skipped(self):
        with patch.object(Path, "exists", side_effect=PermissionError("denied")):
            self.assertFalse(_looks_like_model_dir(Path("/root/.cache/modelscope/model")))


if __name__ == "__main__":
    unittest.main()
