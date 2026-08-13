import unittest
from unittest.mock import patch

from scripts.build_ablation_plan import build_ablation_plan


class AblationPlanTest(unittest.TestCase):
    def test_build_ablation_plan_keeps_single_variable_runs(self):
        config = {
            "base": {
                "model": "auto",
                "train_file": "data/qwen_vqa_sft.jsonl",
                "eval_file": "outputs/dataset/synthetic_change_vqa.jsonl",
                "output_root": "outputs/ablations",
                "epochs": 1,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
                "max_length": 1024,
                "quant_bits": 4,
                "torch_dtype": "bfloat16",
                "lora_rank": 8,
                "learning_rate": 0.0001,
                "seed": 42,
            },
            "runs": [
                {
                    "run_id": "baseline",
                    "factor": "baseline",
                    "value": "rank8_lr1e-4",
                    "expected_outcome": "baseline",
                },
                {
                    "run_id": "rank16",
                    "factor": "lora_rank",
                    "value": 16,
                    "lora_rank": 16,
                    "expected_outcome": "rank ablation",
                },
            ],
        }

        with patch("scripts.build_ablation_plan.resolve_default_model", return_value="/models/qwen"):
            plan = build_ablation_plan(config)

        self.assertEqual(plan["method"], "single-variable ablation")
        self.assertEqual(len(plan["runs"]), 2)
        self.assertIn("--lora_rank", plan["runs"][1]["command"])
        self.assertIn("16", plan["runs"][1]["command"])
        self.assertEqual(plan["runs"][1]["fixed_config"]["seed"], 42)
        self.assertIn("manifest", plan["runs"][1]["evaluation"])
        self.assertEqual(plan["runs"][1]["evaluation"]["input"], "outputs/dataset/synthetic_change_vqa.jsonl")


if __name__ == "__main__":
    unittest.main()
