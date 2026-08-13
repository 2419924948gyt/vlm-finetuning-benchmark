import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import find_qwen_assets


class FindQwenAssetsTest(unittest.TestCase):
    def test_find_adapters_reports_lora_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "run" / "checkpoint-1"
            checkpoint.mkdir(parents=True)
            (checkpoint / "adapter_config.json").write_text("{}", encoding="utf-8")
            (checkpoint / "adapter_model.safetensors").write_bytes(b"adapter")

            with patch("scripts.find_qwen_assets.KNOWN_ADAPTER_ROOTS", [Path(tmp)]):
                with patch("scripts.find_qwen_assets.ROOT", Path(".")):
                    adapters = find_qwen_assets._find_adapters()

            self.assertEqual(len(adapters), 1)
            self.assertTrue(adapters[0]["has_adapter_model"])
            self.assertEqual(adapters[0]["adapter_model_bytes"], 7)

    def test_find_assets_has_expected_sections(self):
        with patch("scripts.find_qwen_assets._wsl_model_status", return_value={"available": True}):
            with patch("scripts.find_qwen_assets._find_adapters", return_value=[]):
                with patch("scripts.find_qwen_assets.model_source_status", return_value={"resolved_model": "unit"}):
                    report = find_qwen_assets.find_assets()

        self.assertIn("current_process_model", report)
        self.assertIn("wsl_model", report)
        self.assertIn("docker_compose_model_mount", report)
        self.assertIn("adapters", report)


if __name__ == "__main__":
    unittest.main()
