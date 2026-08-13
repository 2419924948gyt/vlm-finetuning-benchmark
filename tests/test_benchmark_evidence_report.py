import tempfile
import unittest
from pathlib import Path

from scripts.build_benchmark_evidence_report import build_report
from src.vlm_benchmark.dataset import save_jsonl


class BenchmarkEvidenceReportTest(unittest.TestCase):
    def test_report_states_synthetic_boundary_and_mock_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            readiness = root / "readiness.md"
            audit = root / "audit.md"
            ablations = root / "ablations.md"
            ablation_insights = root / "ablation_insights.md"
            predictions = root / "predictions.jsonl"
            assets = root / "assets.json"
            comparison = root / "comparison.md"
            readiness.write_text("# ready", encoding="utf-8")
            audit.write_text("# audit", encoding="utf-8")
            ablations.write_text("# ablations", encoding="utf-8")
            ablation_insights.write_text("# insights", encoding="utf-8")
            comparison.write_text("# comparison\n\n## Paired Significance", encoding="utf-8")
            assets.write_text(
                """{
  "current_process_model": {"resolved_model": "Qwen/Qwen2.5-VL-3B-Instruct", "source": "fallback"},
  "wsl_model": {"available": true, "path": "/home/gyt/.cache/modelscope/hub/models/Qwen/Qwen2___5-VL-3B-Instruct"},
  "adapters": [{"path": "adapter/checkpoint-1", "has_adapter_model": true, "adapter_model_bytes": 7}]
}
""",
                encoding="utf-8",
            )
            save_jsonl(
                [
                    {
                        "question": "Is there water expansion?",
                        "prediction": "No visible expansion is observed.",
                        "reference": "No obvious water-body expansion is visible.",
                        "category": "remote_sensing_change",
                        "image": "image.png",
                        "model": "mock",
                        "backend": "mock",
                        "task_type": "change_presence",
                        "change_type": "water",
                        "answer_polarity": "negative",
                        "difficulty": "hard",
                        "source": "unit",
                    }
                ],
                predictions,
            )

            report = build_report(
                audit,
                readiness,
                predictions,
                root / "missing_qwen.jsonl",
                root / "missing_adapter.jsonl",
                comparison,
                root / "missing_base_smoke.jsonl",
                root / "missing_adapter_smoke.jsonl",
                root / "missing_smoke_compare.md",
                assets,
                ablations,
                ablation_insights,
                qwen_adapter_label="Fresh QLoRA Adapter",
            )

            self.assertIn("Controlled synthetic benchmark", report)
            self.assertIn("Polarity accuracy: 1.0000", report)
            self.assertIn("missing qwen_base predictions", report)
            self.assertIn("missing fresh_qlora_adapter predictions", report)
            self.assertIn("Fresh QLoRA Adapter", report)
            self.assertIn("WSL ModelScope Qwen: available", report)
            self.assertIn("Real Qwen Smoke Test", report)
            self.assertIn("Qwen Eval24 Base vs Adapter", report)
            self.assertIn("24 balanced synthetic samples", report)
            self.assertIn("Paired Significance", report)
            self.assertIn("2-sample execution proof only", report)
            self.assertIn("bash scripts/wsl_docker_run_qwen_eval.sh", report)
            self.assertIn("wsl_docker_eval_ablation.sh", report)
            self.assertIn("# ablations", report)
            self.assertIn("# insights", report)


if __name__ == "__main__":
    unittest.main()
