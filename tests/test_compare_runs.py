import unittest

from compare_runs import _bootstrap_delta_ci, _build_report, _paired_win_loss, _score, _two_sided_sign_test_p


class CompareRunsTest(unittest.TestCase):
    def test_bootstrap_delta_ci_uses_paired_deltas(self):
        base = [{"char_f1": 0.2}, {"char_f1": 0.4}]
        adapted = [{"char_f1": 0.5}, {"char_f1": 0.8}]

        mean_delta, low, high = _bootstrap_delta_ci(base, adapted, "char_f1", iterations=100, seed=7)

        self.assertAlmostEqual(mean_delta, 0.35)
        self.assertGreaterEqual(low, 0.3)
        self.assertLessEqual(high, 0.4)

    def test_paired_win_loss_reports_sign_test(self):
        base = [{"char_f1": 0.2}, {"char_f1": 0.4}, {"char_f1": 0.8}, {"char_f1": 0.5}]
        adapted = [{"char_f1": 0.5}, {"char_f1": 0.4}, {"char_f1": 0.7}, {"char_f1": 0.9}]

        paired = _paired_win_loss(base, adapted, "char_f1")

        self.assertEqual(paired["wins"], 2)
        self.assertEqual(paired["ties"], 1)
        self.assertEqual(paired["losses"], 1)
        self.assertAlmostEqual(paired["win_rate"], 2 / 3)
        self.assertAlmostEqual(paired["sign_test_p"], 1.0)

    def test_two_sided_sign_test_detects_consistent_wins(self):
        self.assertAlmostEqual(_two_sided_sign_test_p(8, 0), 0.0078125)

    def test_report_includes_paired_significance_section(self):
        rows = [
            {
                "question": "Is there visible building construction?",
                "prediction": "No visible building construction is observed.",
                "reference": "New building construction is visible.",
            }
        ]
        adapted_rows = [
            {
                "question": "Is there visible building construction?",
                "prediction": "New building construction is visible.",
                "reference": "New building construction is visible.",
            }
        ]
        base_scores = [_score(row) for row in rows]
        adapted_scores = [_score(row) for row in adapted_rows]

        report = _build_report("base.jsonl", "adapted.jsonl", rows, adapted_rows, base_scores, adapted_scores)

        self.assertIn("## Paired Significance", report)
        self.assertIn("Exact Sign-Test p", report)


if __name__ == "__main__":
    unittest.main()
