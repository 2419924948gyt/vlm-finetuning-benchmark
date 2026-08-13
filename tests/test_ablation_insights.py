import unittest

from scripts.build_ablation_insights import build_ablation_insights


class AblationInsightsTest(unittest.TestCase):
    def test_interprets_capacity_learning_rate_and_data_ablation(self):
        rows = [
            {
                "run_id": "baseline",
                "factor": "baseline",
                "value": "base",
                "status": "ok",
                "n": 24,
                "semantic_score": 0.6,
                "polarity_accuracy": 0.5,
                "change_type_accuracy": 0.5,
                "unsupported_visual_term_rate": 0.2,
                "char_f1": 0.7,
                "rouge_l": 0.6,
                "bleu1": 0.5,
            },
            {
                "run_id": "rank16",
                "factor": "lora_rank",
                "value": "16",
                "status": "ok",
                "n": 24,
                "semantic_score": 0.6,
                "polarity_accuracy": 0.5,
                "change_type_accuracy": 0.5,
                "unsupported_visual_term_rate": 0.2,
                "char_f1": 0.69,
                "rouge_l": 0.59,
                "bleu1": 0.49,
            },
            {
                "run_id": "positive_only",
                "factor": "training_data",
                "value": "positive_only",
                "status": "ok",
                "n": 24,
                "semantic_score": 0.45,
                "polarity_accuracy": 0.5,
                "change_type_accuracy": 0.4,
                "unsupported_visual_term_rate": 0.55,
                "char_f1": 0.5,
                "rouge_l": 0.4,
                "bleu1": 0.3,
            },
            {
                "run_id": "targeted_failure_mix",
                "factor": "training_data",
                "value": "targeted",
                "status": "ok",
                "n": 24,
                "semantic_score": 0.74,
                "polarity_accuracy": 0.63,
                "change_type_accuracy": 0.71,
                "unsupported_visual_term_rate": 0.1,
                "char_f1": 0.83,
                "rouge_l": 0.72,
                "bleu1": 0.69,
            },
        ]

        report = build_ablation_insights(rows)

        self.assertIn("adapter capacity is not the current bottleneck", report)
        self.assertIn("negative counterfactuals are required", report)
        self.assertIn("targeted hard-case mining", report)
        self.assertIn("Metric Leaders", report)


if __name__ == "__main__":
    unittest.main()
