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
        self.assertEqual(result.predicted_polarity, "positive")
        self.assertTrue(result.polarity_correct)
        self.assertEqual(result.predicted_change_type, "building")
        self.assertTrue(result.change_type_correct)
        self.assertEqual(result.hallucination_terms, [])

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

    def test_semantic_polarity_catches_yes_no_error(self):
        result = evaluate_answer(
            "Yes, there is a visible water-body expansion.",
            "No obvious water-body expansion is visible.",
            "Is there a visible water-body expansion?",
        )
        self.assertEqual(result.predicted_polarity, "positive")
        self.assertEqual(result.reference_polarity, "negative")
        self.assertFalse(result.polarity_correct)
        self.assertEqual(result.predicted_change_type, "water")
        self.assertTrue(result.change_type_correct)

    def test_question_context_supplies_change_type_for_short_answers(self):
        result = evaluate_answer(
            "No visible expansion is observed.",
            "No obvious water-body expansion is visible.",
            "Is there a visible water-body expansion?",
        )
        self.assertEqual(result.predicted_change_type, "water")
        self.assertEqual(result.reference_change_type, "water")
        self.assertTrue(result.change_type_correct)

    def test_unsupported_visual_terms_flag_entity_hallucination(self):
        result = evaluate_answer(
            "A road and water body expanded in the highlighted area.",
            "A new building-like structure appears in the post-event image.",
        )
        self.assertEqual(result.reference_change_type, "building")
        self.assertEqual(result.predicted_change_type, "multiple")
        self.assertFalse(result.change_type_correct)
        self.assertEqual(result.hallucination_rate, 1.0)
        self.assertIn("road", result.hallucination_terms)
        self.assertIn("water", result.hallucination_terms)

    def test_reference_metadata_overrides_ambiguous_reference_text(self):
        result = evaluate_answer(
            "No visible fire or burn damage is present.",
            "Yes, fire or burn damage is visible.",
            "Is there visible fire or burn damage?",
            reference_polarity="positive",
            reference_change_type="fire",
        )

        self.assertEqual(result.reference_polarity, "positive")
        self.assertEqual(result.reference_change_type, "fire")
        self.assertEqual(result.predicted_change_type, "multiple")
        self.assertFalse(result.change_type_correct)


if __name__ == "__main__":
    unittest.main()
