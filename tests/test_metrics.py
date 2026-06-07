import unittest

from src.vlm_benchmark.metrics import evaluate_answer


class MetricsTest(unittest.TestCase):
    def test_exact_match(self):
        result = evaluate_answer("A new building appears", "A new building appears")
        self.assertTrue(result.exact_match)
        self.assertEqual(result.token_overlap, 1.0)
        self.assertEqual(result.bleu1, 1.0)
        self.assertEqual(result.bleu4, 1.0)
        self.assertEqual(result.rouge_l, 1.0)

    def test_partial_match_metrics_are_bounded(self):
        result = evaluate_answer(
            "No visible expansion is observed.",
            "No obvious water-body expansion is visible.",
        )
        self.assertFalse(result.exact_match)
        self.assertGreaterEqual(result.char_f1, 0.0)
        self.assertLessEqual(result.char_f1, 1.0)
        self.assertGreaterEqual(result.rouge_l, 0.0)
        self.assertLessEqual(result.rouge_l, 1.0)


if __name__ == "__main__":
    unittest.main()
